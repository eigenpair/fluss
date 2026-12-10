//! End-of-turn detection for hands-free dictation with models that have no live
//! preview (Cohere Transcribe 2). Those models decode a whole stretch of speech
//! at once, so where it is cut matters: a cut mid-sentence loses context and
//! punctuation. A pause alone is a poor signal (people pause mid-sentence), so
//! this thread listens like a voice assistant does:
//!
//! - Silero VAD streams over the audio and finds speech and pauses;
//! - at each pause, Smart Turn v3.2 scores the turn so far (its last 8 s) for
//!   whether the speaker has finished; if so, the turn is cut right there;
//! - if not, a long silence ends it anyway, and a very long turn is cut at the
//!   next short pause so the text keeps flowing.
//!
//! It runs on its own thread so a decode on the engine thread never delays it.

use crossbeam_channel::{Receiver, Sender};

use crate::app::Ev;
use crate::dsp::SR;
use crate::engine::tcpp::TurnKit;

/// Silero frame probability that starts speech, and the lower one that keeps it going.
const SPEECH_ON: f32 = 0.5;
const SPEECH_OFF: f32 = 0.35;
/// Ask the turn model after this much silence, and the probability that ends the
/// turn then: early only when it's sure, once more with a little more silence.
const ASKS: [(u32, f32); 2] = [(200, 0.8), (600, 0.5)];
/// A turn needs this much speech to count (coughs, clicks and breaths don't).
const MIN_SPEECH_MS: u32 = 250;
/// A turn this long is cut at the next short pause.
const LONG_TURN_S: f32 = 25.0;
const LONG_TURN_PAUSE_MS: u32 = 250;
/// Smart Turn looks at the last 8 s.
const TURN_WINDOW_S: f32 = 8.0;

pub enum TurnCmd {
    /// Load the models now (a model that needs them was selected).
    Preload,
    Unload,
    /// A dictation starts; its audio position 0 is the first sample fed.
    Begin { session: u64, max_silence_ms: u32, hands_free: bool },
    /// The dictation became hands-free (turns only matter then; before, only the VAD runs).
    HandsFree { session: u64 },
    Feed { session: u64, pcm: Vec<f32> },
    End { session: u64 },
}

#[derive(Debug)]
pub enum TurnEv {
    /// The speaker finished a turn at this session sample.
    Close { session: u64, at: usize, p: Option<f32> },
    /// The models could not be loaded; hands-free falls back to pauses.
    Failed(String),
}

pub fn spawn(ev: Sender<Ev>) -> Sender<TurnCmd> {
    let (tx, rx) = crossbeam_channel::unbounded();
    std::thread::Builder::new()
        .name("fluss-turn".into())
        .spawn(move || Worker { rx, ev, kit: None, failed: false, track: None }.run())
        .expect("spawn turn thread");
    tx
}

struct Track {
    session: u64,
    max_silence_ms: u32,
    hands_free: bool,
    /// Audio since `buf_start` (session samples).
    buf: Vec<f32>,
    buf_start: usize,
    /// Session sample where the next VAD frame ends.
    frame_end: usize,
    speaking: bool,
    turn_start: usize,
    speech_ms: u32,
    silence_ms: u32,
    /// How many of `ASKS` were made during this pause.
    asked: usize,
}

struct Worker {
    rx: Receiver<TurnCmd>,
    ev: Sender<Ev>,
    kit: Option<TurnKit>,
    failed: bool,
    track: Option<Track>,
}

impl Worker {
    fn run(mut self) {
        while let Ok(cmd) = self.rx.recv() {
            match cmd {
                TurnCmd::Preload => {
                    self.ensure();
                }
                TurnCmd::Unload => {
                    self.track = None;
                    self.kit = None;
                    self.failed = false;
                }
                TurnCmd::Begin { session, max_silence_ms, hands_free } => {
                    if self.ensure() {
                        if let Some(k) = self.kit.as_mut() {
                            k.reset();
                            self.track = Some(Track {
                                session,
                                max_silence_ms,
                                hands_free,
                                buf: Vec::new(),
                                buf_start: 0,
                                frame_end: k.frame,
                                speaking: false,
                                turn_start: 0,
                                speech_ms: 0,
                                silence_ms: 0,
                                asked: 0,
                            });
                        }
                    }
                }
                TurnCmd::HandsFree { session } => {
                    if let Some(t) = self.track.as_mut().filter(|t| t.session == session) {
                        t.hands_free = true;
                    }
                }
                TurnCmd::Feed { session, pcm } => self.feed(session, &pcm),
                TurnCmd::End { session } => {
                    if self.track.as_ref().is_some_and(|t| t.session == session) {
                        self.track = None;
                    }
                }
            }
        }
    }

    fn ensure(&mut self) -> bool {
        if self.kit.is_some() {
            return true;
        }
        if self.failed {
            return false;
        }
        let t = std::time::Instant::now();
        match TurnKit::load() {
            Ok(k) => {
                log::info!("turn detection ready in {} ms", t.elapsed().as_millis());
                self.kit = Some(k);
                true
            }
            Err(e) => {
                log::error!("turn detection unavailable: {e:#}");
                self.failed = true;
                let _ = self.ev.send(Ev::Turn(TurnEv::Failed(format!("{e:#}"))));
                false
            }
        }
    }

    fn feed(&mut self, session: u64, pcm: &[f32]) {
        let (Some(kit), Some(t)) = (self.kit.as_mut(), self.track.as_mut()) else { return };
        if t.session != session {
            return;
        }
        t.buf.extend_from_slice(pcm);
        let probs = match kit.feed(pcm) {
            Ok(p) => p,
            Err(e) => {
                log::warn!("VAD: {e:#}");
                return;
            }
        };
        let frame = kit.frame;
        let frame_ms = (frame * 1000 / SR) as u32;
        for p in probs {
            let end = t.frame_end;
            t.frame_end += frame;
            let speech = p >= if t.speaking && t.silence_ms == 0 { SPEECH_OFF } else { SPEECH_ON };
            if speech {
                if !t.speaking {
                    t.speaking = true;
                    t.turn_start = end.saturating_sub(frame);
                    t.speech_ms = 0;
                }
                t.speech_ms += frame_ms;
                t.silence_ms = 0;
                t.asked = 0;
                continue;
            }
            if !t.speaking {
                continue;
            }
            t.silence_ms += frame_ms;
            if !t.hands_free {
                continue; // holding to talk: the release ends it, not a turn
            }
            if t.speech_ms < MIN_SPEECH_MS {
                if t.silence_ms >= 600 {
                    t.speaking = false; // a blip, not a turn
                }
                continue;
            }
            let long = (end - t.turn_start) as f32 / SR as f32 > LONG_TURN_S;
            let mut close: Option<Option<f32>> = None;
            if t.silence_ms >= t.max_silence_ms || (long && t.silence_ms >= LONG_TURN_PAUSE_MS) {
                close = Some(None);
            } else if t.asked < ASKS.len() && t.silence_ms >= ASKS[t.asked].0 {
                let threshold = ASKS[t.asked].1;
                t.asked += 1;
                let from = t.turn_start.saturating_sub(SR / 5).max(end.saturating_sub((TURN_WINDOW_S * SR as f32) as usize)).max(t.buf_start);
                let a = from - t.buf_start;
                let b = (end - t.buf_start).min(t.buf.len());
                if b > a {
                    let started = std::time::Instant::now();
                    match kit.end_of_turn(&t.buf[a..b]) {
                        Ok(p) => {
                            log::debug!("turn: p={p:.2} after {:.1}s of speech, {} ms of silence ({} ms)", t.speech_ms as f32 / 1000.0, t.silence_ms, started.elapsed().as_millis());
                            if p >= threshold {
                                close = Some(Some(p));
                            }
                        }
                        Err(e) => log::warn!("turn model: {e:#}"),
                    }
                }
            }
            if let Some(p) = close {
                t.speaking = false;
                t.silence_ms = 0;
                let _ = self.ev.send(Ev::Turn(TurnEv::Close { session, at: end, p }));
            }
        }
        // Keep only what a turn can still need.
        let keep_from = if t.speaking { t.turn_start.saturating_sub(SR) } else { t.frame_end.saturating_sub(SR) };
        let keep_from = keep_from.max(t.frame_end.saturating_sub(40 * SR));
        if keep_from > t.buf_start + 10 * SR {
            let cut = (keep_from - t.buf_start).min(t.buf.len());
            t.buf.drain(..cut);
            t.buf_start += cut;
        }
    }
}

/// Developer tool: `fluss-daemon --turn-bench <file.wav>` streams a recording
/// through turn detection in 20 ms pieces and prints where turns end.
pub fn bench(wav: &std::path::Path, max_silence_ms: u32, model: Option<&str>) -> anyhow::Result<()> {
    let pcm = crate::dsp::read_wav(wav)?;
    let mut asr: Option<Box<dyn crate::engine::Engine>> = match model {
        Some(id) => {
            let mut cfg = fluss_core::config::Config::load().unwrap_or_default();
            cfg.model.id = id.to_string();
            Some(Box::new(crate::engine::tcpp::Asr::load(&crate::engine::EngineSpec::from_config(&cfg), &|_, _| {})?))
        }
        None => None,
    };
    let (ev_tx, ev_rx) = crossbeam_channel::unbounded();
    let (_cmd_tx, cmd_rx) = crossbeam_channel::unbounded();
    let mut w = Worker { rx: cmd_rx, ev: ev_tx, kit: None, failed: false, track: None };
    if !w.ensure() {
        anyhow::bail!("turn models unavailable");
    }
    let k = w.kit.as_mut().unwrap();
    k.reset();
    w.track = Some(Track {
        session: 1,
        max_silence_ms,
        hands_free: true,
        buf: Vec::new(),
        buf_start: 0,
        frame_end: k.frame,
        speaking: false,
        turn_start: 0,
        speech_ms: 0,
        silence_ms: 0,
        asked: 0,
    });
    let t = std::time::Instant::now();
    let mut last = 0usize;
    for piece in pcm.chunks(320) {
        w.feed(1, piece);
        while let Ok(Ev::Turn(TurnEv::Close { at, p, .. })) = ev_rx.try_recv() {
            let text = match asr.as_mut() {
                Some(e) => e.transcribe(&pcm[last..at.min(pcm.len())], &Default::default())?.text,
                None => String::new(),
            };
            println!("turn {:>6.2}s - {:>6.2}s  {:<22} {text}", last as f32 / SR as f32, at as f32 / SR as f32, p.map(|p| format!("end of turn p={p:.2}")).unwrap_or_else(|| "silence / long turn".into()));
            last = at;
        }
    }
    println!("{:.1}s of audio in {} ms", pcm.len() as f32 / SR as f32, t.elapsed().as_millis());
    Ok(())
}
