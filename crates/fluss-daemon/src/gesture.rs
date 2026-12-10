//! What the dictation shortcuts mean over time: hold to talk, tap, double-tap
//! to lock hands-free, press again to stop, system shortcuts that merely share
//! the modifiers. Pure and unit-tested: the controller feeds it hotkey events and
//! timer ticks, and carries out the commands it returns.
//!
//! The key rule is that every physical hold of push-to-talk belongs to exactly
//! one gesture. A hold that already did its job (it locked hands-free, or
//! stopped it) is *latched*: the rest of it (Space of Ctrl+Win+Space, the
//! release) is ignored, so a stop can never turn into a new start.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Hold,
    HandsFree,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmd {
    /// Start capturing. A modifier-only hold starts silently; `Show` follows
    /// once it is clearly not the start of a system shortcut (Ctrl+Win+Arrow).
    Start(Mode),
    /// Show the overlay and play the start sound.
    Show,
    /// The running hold becomes hands-free.
    Lock,
    /// Stop listening: finish, type the text.
    Release,
    /// Drop the dictation. Quiet: no sound or message (a shortcut that wasn't for Fluss).
    Cancel { quiet: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Input {
    PttDown,
    PttUp,
    /// The hands-free shortcut on its own (or the tray).
    HandsFree,
    /// The hands-free key while push-to-talk is held.
    HandsFreeHeld,
    Cancel,
    /// Another key while push-to-talk is held.
    OtherKey,
}

#[derive(Debug, Clone, Copy)]
pub struct Cfg {
    pub double_tap: bool,
    /// Max gap between the release of the first tap and the second press.
    pub double_tap_gap: Duration,
    /// A press shorter than this, with no speech, is a tap.
    pub tap_max: Duration,
    /// A modifier-only hold is announced after this long (0: at once).
    pub arm: Duration,
    /// Another key this soon after the press means a system shortcut, not dictation.
    pub other_key_window: Duration,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            double_tap: true,
            double_tap_gap: Duration::from_millis(320),
            tap_max: Duration::from_millis(260),
            arm: Duration::from_millis(120),
            other_key_window: Duration::from_millis(1500),
        }
    }
}

/// What the gesture needs to know about the running dictation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Facts {
    /// Clear speech so far (a press with speech is a dictation, not a tap).
    pub speech: bool,
    /// Any voice at all (a tap with none is dropped silently).
    pub voice: bool,
    /// Some text was typed already.
    pub typed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum St {
    Idle,
    Hold { start: Instant, shown: bool },
    TapWait { start: Instant, up: Instant, shown: bool },
    Free,
    /// Push-to-talk is still held, but this hold already did its job.
    Latched { free: bool },
}

#[derive(Debug)]
pub struct Gesture {
    cfg: Cfg,
    st: St,
    held: bool,
}

impl Gesture {
    pub fn new(cfg: Cfg) -> Self {
        Self { cfg, st: St::Idle, held: false }
    }

    pub fn set_cfg(&mut self, cfg: Cfg) {
        self.cfg = cfg;
    }

    /// A dictation this gesture started is (still) supposed to be capturing.
    pub fn expects_capture(&self) -> bool {
        matches!(self.st, St::Hold { .. } | St::TapWait { .. } | St::Free | St::Latched { free: true })
    }

    /// The dictation ended for another reason (error, the rule popup, the CLI).
    pub fn ended(&mut self) {
        self.st = if self.held { St::Latched { free: false } } else { St::Idle };
    }

    /// The controller started or stopped a dictation outside of the shortcuts.
    pub fn external(&mut self, mode: Option<Mode>) {
        self.st = match (mode, self.held) {
            (Some(_), true) => St::Latched { free: true },
            (Some(_), false) => St::Free,
            (None, _) => return self.ended(),
        };
    }

    pub fn tick(&mut self, now: Instant, f: Facts) -> Vec<Cmd> {
        let mut out = Vec::new();
        match self.st {
            St::Hold { start, shown: false } if now.duration_since(start) >= self.cfg.arm => {
                self.st = St::Hold { start, shown: true };
                out.push(Cmd::Show);
            }
            St::TapWait { up, .. } if now.duration_since(up) > self.cfg.double_tap_gap => {
                self.st = St::Idle;
                out.push(if f.voice { Cmd::Release } else { Cmd::Cancel { quiet: true } });
            }
            _ => {}
        }
        out
    }

    pub fn on(&mut self, input: Input, now: Instant, f: Facts) -> Vec<Cmd> {
        // Resolve anything already due, so a late event can't land in a stale state.
        let mut out = self.tick(now, f);
        match input {
            Input::PttDown => self.held = true,
            Input::PttUp => self.held = false,
            _ => {}
        }
        let shown_now = self.cfg.arm.is_zero();
        match (self.st, input) {
            // ---- push-to-talk pressed
            (St::Idle, Input::PttDown) => {
                self.st = St::Hold { start: now, shown: shown_now };
                out.push(Cmd::Start(Mode::Hold));
                if shown_now {
                    out.push(Cmd::Show);
                }
            }
            (St::TapWait { shown, .. }, Input::PttDown) => {
                // Second tap in time: lock hands-free.
                if !shown {
                    out.push(Cmd::Show);
                }
                out.push(Cmd::Lock);
                self.st = St::Latched { free: true };
            }
            (St::Free, Input::PttDown) => {
                out.push(Cmd::Release);
                self.st = St::Latched { free: false };
            }

            // ---- push-to-talk released
            (St::Hold { start, shown }, Input::PttUp) => {
                let tap = self.cfg.double_tap && now.duration_since(start) < self.cfg.tap_max && !f.speech;
                if tap {
                    self.st = St::TapWait { start, up: now, shown };
                } else {
                    out.push(Cmd::Release);
                    self.st = St::Idle;
                }
            }
            (St::Latched { free }, Input::PttUp) => self.st = if free { St::Free } else { St::Idle },

            // ---- hands-free key while holding push-to-talk
            (St::Hold { shown, .. }, Input::HandsFreeHeld) => {
                if !shown {
                    out.push(Cmd::Show);
                }
                out.push(Cmd::Lock);
                self.st = St::Latched { free: true };
            }
            (St::Idle, Input::HandsFreeHeld) => {
                // Push-to-talk is held but its dictation already ended (an error, a cancel).
                out.extend([Cmd::Start(Mode::HandsFree), Cmd::Show]);
                self.st = St::Latched { free: true };
            }
            (St::Free, Input::HandsFreeHeld) => {
                out.push(Cmd::Release);
                self.st = St::Latched { free: false };
            }

            // ---- the hands-free shortcut on its own
            (St::Idle, Input::HandsFree) => {
                out.extend([Cmd::Start(Mode::HandsFree), Cmd::Show]);
                self.st = St::Free;
            }
            (St::Hold { shown, .. }, Input::HandsFree) => {
                if !shown {
                    out.push(Cmd::Show);
                }
                out.push(Cmd::Lock);
                self.st = if self.held { St::Latched { free: true } } else { St::Free };
            }
            (St::TapWait { shown, .. }, Input::HandsFree) => {
                if !shown {
                    out.push(Cmd::Show);
                }
                out.push(Cmd::Lock);
                self.st = St::Free;
            }
            (St::Free, Input::HandsFree) => {
                out.push(Cmd::Release);
                self.st = St::Idle;
            }
            (St::Latched { free: true }, Input::HandsFree) => {
                out.push(Cmd::Release);
                self.st = St::Latched { free: false };
            }
            (St::Latched { free: false }, Input::HandsFree) => {
                out.extend([Cmd::Start(Mode::HandsFree), Cmd::Show]);
                self.st = St::Latched { free: true };
            }

            // ---- another key while holding: a system shortcut?
            (St::Hold { start, .. }, Input::OtherKey) => {
                if now.duration_since(start) < self.cfg.other_key_window && !f.typed {
                    out.push(Cmd::Cancel { quiet: true });
                    self.st = St::Latched { free: false };
                }
            }

            // ---- Escape
            (St::Hold { .. } | St::TapWait { .. } | St::Free | St::Latched { free: true }, Input::Cancel) => {
                out.push(Cmd::Cancel { quiet: false });
                self.st = if self.held { St::Latched { free: false } } else { St::Idle };
            }
            (St::Idle | St::Latched { free: false }, Input::Cancel) => {
                // Nothing capturing; the controller may still drop text that is being finished.
                out.push(Cmd::Cancel { quiet: false });
            }

            _ => {}
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct T {
        g: Gesture,
        t: Instant,
        f: Facts,
    }

    impl T {
        fn new() -> Self {
            Self { g: Gesture::new(Cfg::default()), t: Instant::now(), f: Facts::default() }
        }
        fn at(&mut self, ms: u64, i: Input) -> Vec<Cmd> {
            self.t += Duration::from_millis(ms);
            self.g.on(i, self.t, self.f)
        }
        fn wait(&mut self, ms: u64) -> Vec<Cmd> {
            let mut out = Vec::new();
            for _ in 0..ms / 10 {
                self.t += Duration::from_millis(10);
                out.extend(self.g.tick(self.t, self.f));
            }
            out
        }
    }

    use Cmd::{Lock, Release, Show, Start};
    use Input::{HandsFree, HandsFreeHeld, OtherKey, PttDown, PttUp};
    const ESC: Input = Input::Cancel;
    const fn cancel(quiet: bool) -> Cmd {
        Cmd::Cancel { quiet }
    }

    #[test]
    fn hold_to_talk() {
        let mut t = T::new();
        assert_eq!(t.at(0, PttDown), vec![Start(Mode::Hold)]);
        assert_eq!(t.wait(200), vec![Show]);
        t.f.speech = true;
        assert_eq!(t.at(1500, PttUp), vec![Release]);
        assert!(!t.g.expects_capture());
    }

    #[test]
    fn short_hold_with_speech_is_a_dictation_not_a_tap() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.f.speech = true;
        assert_eq!(t.at(100, PttUp), vec![Release], "not announced yet: released before the arm time");
    }

    #[test]
    fn single_tap_without_voice_is_dropped_quietly() {
        let mut t = T::new();
        t.at(0, PttDown);
        assert_eq!(t.at(80, PttUp), vec![]);
        assert_eq!(t.wait(400), vec![cancel(true)]);
        assert_eq!(t.at(10, PttDown), vec![Start(Mode::Hold)], "idle again");
    }

    #[test]
    fn double_tap_locks_and_next_press_stops() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.at(80, PttUp);
        assert_eq!(t.at(120, PttDown), vec![Show, Lock]);
        assert_eq!(t.at(80, PttUp), vec![], "the second tap's release is part of the lock");
        assert!(t.g.expects_capture());
        assert_eq!(t.wait(2000), vec![]);
        assert_eq!(t.at(10, PttDown), vec![Release]);
        assert_eq!(t.at(80, PttUp), vec![]);
        assert!(!t.g.expects_capture());
        assert_eq!(t.at(500, PttDown), vec![Start(Mode::Hold)]);
    }

    #[test]
    fn second_tap_too_late_is_a_new_hold() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.at(80, PttUp);
        // The tap expires during the gap even without a timer tick in between.
        assert_eq!(t.at(500, PttDown), vec![cancel(true), Start(Mode::Hold)]);
    }

    #[test]
    fn ctrl_win_space_from_idle_starts_hands_free_once() {
        let mut t = T::new();
        assert_eq!(t.at(0, PttDown), vec![Start(Mode::Hold)]);
        assert_eq!(t.at(40, HandsFreeHeld), vec![Show, Lock]);
        assert_eq!(t.at(60, PttUp), vec![]);
        assert!(t.g.expects_capture());
        // Stop with the same chord: Ctrl+Win (stops), Space (part of it), release.
        assert_eq!(t.at(3000, PttDown), vec![Release]);
        assert_eq!(t.at(40, HandsFreeHeld), vec![], "must not restart");
        assert_eq!(t.at(60, PttUp), vec![]);
        assert!(!t.g.expects_capture());
    }

    #[test]
    fn system_shortcut_cancels_silently_before_anything_shows() {
        let mut t = T::new();
        assert_eq!(t.at(0, PttDown), vec![Start(Mode::Hold)]);
        assert_eq!(t.at(60, OtherKey), vec![cancel(true)]);
        assert_eq!(t.wait(500), vec![], "never shown");
        assert_eq!(t.at(10, OtherKey), vec![]);
        assert_eq!(t.at(10, PttUp), vec![]);
        assert_eq!(t.at(300, PttDown), vec![Start(Mode::Hold)]);
    }

    #[test]
    fn other_key_late_in_a_dictation_is_ignored() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.f.typed = true;
        assert_eq!(t.at(500, OtherKey), vec![Show], "announced, nothing else");
        t.f.typed = false;
        t.f.speech = true;
        assert_eq!(t.at(2000, OtherKey), vec![]);
        assert_eq!(t.at(100, PttUp), vec![Release]);
    }

    #[test]
    fn escape_cancels_loudly() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.wait(200);
        assert_eq!(t.at(100, ESC), vec![cancel(false)]);
        assert_eq!(t.at(100, PttUp), vec![]);
        assert_eq!(t.at(100, PttDown), vec![Start(Mode::Hold)]);
    }

    #[test]
    fn standalone_hands_free_toggles() {
        let mut t = T::new();
        assert_eq!(t.at(0, HandsFree), vec![Start(Mode::HandsFree), Show]);
        assert_eq!(t.at(2000, HandsFree), vec![Release]);
        assert_eq!(t.at(100, HandsFree), vec![Start(Mode::HandsFree), Show]);
        assert_eq!(t.at(100, PttDown), vec![Release]);
        assert_eq!(t.at(100, PttUp), vec![]);
    }

    #[test]
    fn failed_start_waits_for_release() {
        let mut t = T::new();
        t.at(0, PttDown);
        t.g.ended(); // e.g. the model isn't installed
        assert!(!t.g.expects_capture());
        assert_eq!(t.at(100, PttUp), vec![]);
        assert_eq!(t.at(100, PttDown), vec![Start(Mode::Hold)]);
    }

    #[test]
    fn rapid_holds_each_get_their_own_dictation() {
        let mut t = T::new();
        t.f.speech = true;
        let mut cmds = Vec::new();
        for _ in 0..4 {
            cmds.extend(t.at(50, PttDown));
            cmds.extend(t.at(400, PttUp));
        }
        let starts = cmds.iter().filter(|c| **c == Start(Mode::Hold)).count();
        let releases = cmds.iter().filter(|c| **c == Release).count();
        assert_eq!((starts, releases), (4, 4));
    }

    #[test]
    fn key_ptt_shows_at_once() {
        let mut t = T::new();
        t.g.set_cfg(Cfg { arm: Duration::ZERO, ..Cfg::default() });
        assert_eq!(t.at(0, PttDown), vec![Start(Mode::Hold), Show]);
    }

    #[test]
    fn double_tap_can_be_disabled() {
        let mut t = T::new();
        t.g.set_cfg(Cfg { double_tap: false, ..Cfg::default() });
        t.at(0, PttDown);
        assert_eq!(t.at(80, PttUp), vec![Release]);
    }
}
