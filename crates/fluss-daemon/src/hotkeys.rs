//! Global shortcuts via low-level keyboard/mouse hooks on a dedicated thread.
//!
//! Two layers:
//! - [`Machine`]: pure, unit-tested logic. It tracks every physically held key
//!   (left and right modifiers apart), matches shortcuts against exactly what is
//!   held, and decides what to swallow.
//! - the Windows layer: the hooks, plus a 50 ms timer that keeps the machine
//!   honest. A hook can miss a key release (Win+L, a UAC prompt, releasing keys
//!   in an app running as administrator, another hook eating the event). A key
//!   the machine thinks is held, but that Windows reports as up, is released
//!   after a short grace period, so a lost release can never leave a phantom
//!   Ctrl or Win behind that turns a lone Space or R into a shortcut. The timer
//!   also notices when Windows silently drops the hooks (it does that to hooks
//!   it considers slow) and installs them again.
//!
//! The hook callback does only bookkeeping and a channel send, so it never adds
//! input latency. Modifier-only push-to-talk (Ctrl+Win) passes the modifiers
//! through (so Ctrl+Win+Arrow etc. keep working) and injects a neutral key so
//! releasing Win never opens the Start menu. Keys that complete a Fluss shortcut
//! are swallowed.
//!
//! It also tracks a "user input epoch": any key or click that isn't ours bumps
//! it, which tells continuation that the text field may have changed.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};

use crossbeam_channel::Sender;
use fluss_core::config::Hotkeys as HotkeyCfg;
use fluss_core::hotkey::{Hotkey, Key, Mods};
use parking_lot::{Mutex, RwLock};

use crate::app::Ev;

/// `dwExtraInfo` of every input Fluss injects (typing, paste, the mask key).
/// The hook ignores exactly these, and nothing else: keys other tools inject on
/// the user's behalf (remappers like PowerToys or AutoHotkey) still count.
pub const OWN_INPUT: usize = 0x464C_5353; // "FLSS"

/// A pressed key Fluss treats as missing its release after Windows has reported it up this long.
const STALE_MS: u64 = 150;
/// Keys younger than this are never reconciled (Windows updates its key state just after the hook).
const MIN_HELD_MS: u64 = 300;
/// A held key auto-repeats at least this often (the longest repeat delay Windows offers is 1 s).
/// A "repeat" after a longer silence is a new press whose earlier release was lost.
const REPEAT_GAP_MS: u64 = 1100;

#[derive(Debug, Clone, PartialEq)]
pub enum HotkeyEv {
    PttDown,
    PttUp,
    /// The hands-free shortcut pressed on its own.
    HandsFree,
    /// The hands-free key pressed while push-to-talk is held (Ctrl+Win, then Space).
    HandsFreeHeld,
    AddRule,
    Cancel,
    /// Another key was pressed while holding push-to-talk (a system shortcut).
    OtherKey,
    /// Push-to-talk was pressed in an app running as administrator: Windows hides
    /// its input from Fluss and blocks typing into it.
    Blocked,
    Recorded(Option<Hotkey>),
}

/// A dictation is running (enables the cancel key).
pub static ACTIVE: AtomicBool = AtomicBool::new(false);
pub static PAUSED: AtomicBool = AtomicBool::new(false);
pub static RECORDING: AtomicBool = AtomicBool::new(false);
/// While the rule popup is open, typing in it must not count as user input.
pub static EPOCH_FROZEN: AtomicBool = AtomicBool::new(false);
pub static USER_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Physically held modifiers: 1 ctrl, 2 shift, 4 alt, 8 meta.
pub static MODS_DOWN: AtomicU8 = AtomicU8::new(0);

static BINDINGS: RwLock<Option<HotkeyCfg>> = RwLock::new(None);
static TRACE: Mutex<VecDeque<String>> = Mutex::new(VecDeque::new());
const TRACE_LEN: usize = 300;

pub fn set_bindings(cfg: &HotkeyCfg) {
    *BINDINGS.write() = Some(cfg.clone());
}

pub fn epoch() -> u64 {
    USER_EPOCH.load(Ordering::SeqCst)
}

fn bump_epoch() {
    if !EPOCH_FROZEN.load(Ordering::Relaxed) {
        USER_EPOCH.fetch_add(1, Ordering::SeqCst);
    }
}

/// Modifiers that make typed text turn into shortcuts.
pub fn blocking_mods_down() -> bool {
    MODS_DOWN.load(Ordering::SeqCst) & (1 | 4 | 8) != 0
}

/// The most recent key events and what the machine made of them (`fluss doctor`, bug reports).
pub fn trace() -> Vec<String> {
    TRACE.lock().iter().cloned().collect()
}

fn trace_push(line: String) {
    let mut t = TRACE.lock();
    if t.len() >= TRACE_LEN {
        t.pop_front();
    }
    t.push_back(line);
}

// ------------------------------------------------------------------ key codes

/// Windows virtual-key codes are the key identity everywhere (mouse buttons too).
const KEY_CODES: &[(u16, Key)] = &[
    (0x04, Key::MouseMiddle),
    (0x05, Key::Mouse4),
    (0x06, Key::Mouse5),
    (0x08, Key::Backspace),
    (0x09, Key::Tab),
    (0x0D, Key::Enter),
    (0x13, Key::Pause),
    (0x14, Key::CapsLock),
    (0x1B, Key::Escape),
    (0x20, Key::Space),
    (0x21, Key::PageUp),
    (0x22, Key::PageDown),
    (0x23, Key::End),
    (0x24, Key::Home),
    (0x25, Key::Left),
    (0x26, Key::Up),
    (0x27, Key::Right),
    (0x28, Key::Down),
    (0x2C, Key::PrintScreen),
    (0x2D, Key::Insert),
    (0x2E, Key::Delete),
    (0x91, Key::ScrollLock),
    (0xA1, Key::RightShift),
    (0xA3, Key::RightCtrl),
    (0xA5, Key::RightAlt),
    (0xBA, Key::Semicolon),
    (0xBB, Key::Equal),
    (0xBC, Key::Comma),
    (0xBD, Key::Minus),
    (0xBE, Key::Period),
    (0xBF, Key::Slash),
    (0xC0, Key::Grave),
    (0xDB, Key::BracketLeft),
    (0xDC, Key::Backslash),
    (0xDD, Key::BracketRight),
    (0xDE, Key::Quote),
];

pub fn key_vk(k: Key) -> Option<u16> {
    match k {
        Key::Char(c) if c.is_ascii_alphanumeric() => Some(c.to_ascii_uppercase() as u16),
        Key::F(n) if (1..=24).contains(&n) => Some(0x70 + n as u16 - 1),
        _ => KEY_CODES.iter().find(|(_, x)| *x == k).map(|(vk, _)| *vk),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Input {
    Ctrl,
    Shift,
    Alt,
    Meta,
    Key(Key),
    /// A key Fluss has no name for (still counts for "other key" / input epoch).
    Other(u16),
}

impl Input {
    fn is_mod(self) -> bool {
        matches!(self, Input::Ctrl | Input::Shift | Input::Alt | Input::Meta)
    }
    fn key(self) -> Option<Key> {
        match self {
            Input::Key(k) => Some(k),
            _ => None,
        }
    }
}

/// What a virtual key means under the current bindings. A right-hand modifier
/// bound on its own (`RightAlt`) is a key, not a modifier.
pub fn classify(vk: u16, b: &HotkeyCfg) -> Input {
    let bound = |k: Key| [b.push_to_talk.key, b.hands_free.key, b.add_rule.key, b.cancel.key].contains(&Some(k));
    match vk {
        0xA5 if bound(Key::RightAlt) => Input::Key(Key::RightAlt),
        0xA3 if bound(Key::RightCtrl) => Input::Key(Key::RightCtrl),
        0xA1 if bound(Key::RightShift) => Input::Key(Key::RightShift),
        0xA2 | 0xA3 | 0x11 => Input::Ctrl,
        0xA0 | 0xA1 | 0x10 => Input::Shift,
        0xA4 | 0xA5 | 0x12 => Input::Alt,
        0x5B | 0x5C => Input::Meta,
        0x41..=0x5A | 0x30..=0x39 => Input::Key(Key::Char(char::from_u32(vk as u32).unwrap())),
        0x70..=0x87 => Input::Key(Key::F((vk - 0x70 + 1) as u8)),
        _ => KEY_CODES.iter().find(|(c, _)| *c == vk).map(|(_, k)| Input::Key(*k)).unwrap_or(Input::Other(vk)),
    }
}

fn subset(a: Mods, b: Mods) -> bool {
    (!a.ctrl || b.ctrl) && (!a.shift || b.shift) && (!a.alt || b.alt) && (!a.meta || b.meta)
}

fn union(a: Mods, b: Mods) -> Mods {
    Mods { ctrl: a.ctrl || b.ctrl, shift: a.shift || b.shift, alt: a.alt || b.alt, meta: a.meta || b.meta }
}

fn mods_bits(m: Mods) -> u8 {
    m.ctrl as u8 | (m.shift as u8) << 1 | (m.alt as u8) << 2 | (m.meta as u8) << 3
}

// ------------------------------------------------------------------ pure state machine

#[derive(Debug, Clone)]
struct Held {
    vk: u16,
    input: Input,
    swallowed: bool,
    since: u64,
    /// Last press or auto-repeat of this key.
    last_seen: u64,
    /// When Windows first reported this key up while we still think it is held.
    missing_since: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ptt {
    /// Modifier-only push-to-talk (Ctrl+Win).
    Chord,
    /// Push-to-talk on a key or mouse button (this virtual key).
    Key(u16),
}

#[derive(Debug, Default)]
struct Rec {
    on: bool,
    mods: Mods,
    key: Option<Key>,
    any: bool,
}

#[derive(Debug, Default)]
pub struct Machine {
    held: Vec<Held>,
    ptt: Option<Ptt>,
    rec: Rec,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Flags {
    /// A dictation is running (Escape cancels it).
    pub active: bool,
    /// The settings app is recording a new shortcut.
    pub recording: bool,
    /// Shortcuts are paused from the tray.
    pub paused: bool,
}

#[derive(Debug, Default, PartialEq)]
pub struct Outcome {
    pub swallow: bool,
    pub events: Vec<HotkeyEv>,
    /// Inject the neutral mask key (prevents Start menu / menu bar on release).
    pub mask: bool,
    pub user_input: bool,
}

impl Outcome {
    fn merge(&mut self, o: Outcome) {
        self.swallow |= o.swallow;
        self.events.extend(o.events);
        self.mask |= o.mask;
        self.user_input |= o.user_input;
    }
}

impl Machine {
    /// Modifiers currently held.
    pub fn mods(&self) -> Mods {
        let mut m = Mods::default();
        for h in &self.held {
            match h.input {
                Input::Ctrl => m.ctrl = true,
                Input::Shift => m.shift = true,
                Input::Alt => m.alt = true,
                Input::Meta => m.meta = true,
                _ => {}
            }
        }
        m
    }

    pub fn held_count(&self) -> usize {
        self.held.len()
    }

    pub fn ptt_active(&self) -> bool {
        self.ptt.is_some()
    }

    /// One key event. `now` is a millisecond clock (only differences matter).
    pub fn on(&mut self, b: &HotkeyCfg, vk: u16, down: bool, now: u64, f: Flags) -> Outcome {
        if f.recording != self.rec.on {
            self.rec = Rec { on: f.recording, ..Default::default() };
        }
        let input = classify(vk, b);
        if down {
            self.down(b, vk, input, now, f)
        } else {
            self.up(b, vk, input, f)
        }
    }

    fn mark_swallowed(&mut self, vk: u16) {
        if let Some(h) = self.held.iter_mut().find(|h| h.vk == vk) {
            h.swallowed = true;
        }
    }

    fn down(&mut self, b: &HotkeyCfg, vk: u16, input: Input, now: u64, f: Flags) -> Outcome {
        let mut o = Outcome::default();
        if let Some(h) = self.held.iter_mut().find(|h| h.vk == vk) {
            if now.saturating_sub(h.last_seen) <= REPEAT_GAP_MS {
                // Auto-repeat: proof the key is still down.
                h.last_seen = now;
                h.missing_since = None;
                o.swallow = h.swallowed;
                return o;
            }
            // Its release was lost (a swallowed key Windows can't vouch for): a new press.
            o = self.up(b, vk, input, f);
            o.swallow = false;
        }
        let mods_before = self.mods();
        // Keys we swallowed don't count: Windows and the focused app never saw them.
        let keys_before = self.held.iter().any(|h| !h.input.is_mod() && !h.swallowed);
        self.held.push(Held { vk, input, swallowed: false, since: now, last_seen: now, missing_since: None });

        if f.recording {
            self.rec.any = true;
            let m = self.mods();
            if m.count() >= self.rec.mods.count() {
                self.rec.mods = m;
            }
            if let Input::Key(k) = input {
                self.rec.key = Some(k);
            }
            self.mark_swallowed(vk);
            o.swallow = true;
            o.mask = true;
            return o;
        }
        if f.paused {
            o.user_input = !input.is_mod();
            return o;
        }
        let mods_now = self.mods();
        let key = input.key();
        let ptt = b.push_to_talk;

        // Push-to-talk on a real key (F9, Mouse4, Ctrl+Shift+Space, RightAlt...).
        if let Some(pk) = ptt.key {
            if key == Some(pk) && mods_before == ptt.mods && self.ptt.is_none() {
                self.ptt = Some(Ptt::Key(vk));
                self.mark_swallowed(vk);
                o.events.push(HotkeyEv::PttDown);
                o.swallow = true;
                o.mask = mods_before.meta || mods_before.alt;
                return o;
            }
        }
        if input.is_mod() {
            if ptt.key.is_none() && self.ptt.is_none() && mods_now == ptt.mods && !keys_before {
                self.ptt = Some(Ptt::Chord);
                o.events.push(HotkeyEv::PttDown);
                o.mask = mods_now.meta || mods_now.alt;
            } else if self.ptt.is_some() {
                o.events.push(HotkeyEv::OtherKey);
            }
            return o;
        }
        // A non-modifier key while push-to-talk is held: the rest of a shortcut
        // that shares its modifiers (Space, R, Escape), or a system shortcut.
        if self.ptt.is_some() {
            let fits = |h: &Hotkey| h.key.is_some() && h.key == key && subset(mods_before, union(h.mods, ptt.mods));
            let ev = if fits(&b.hands_free) {
                Some(HotkeyEv::HandsFreeHeld)
            } else if fits(&b.add_rule) {
                Some(HotkeyEv::AddRule)
            } else if fits(&b.cancel) {
                Some(HotkeyEv::Cancel)
            } else {
                None
            };
            match ev {
                Some(e) => {
                    self.mark_swallowed(vk);
                    o.events.push(e);
                    o.swallow = true;
                }
                None => {
                    o.events.push(HotkeyEv::OtherKey);
                    o.user_input = true;
                }
            }
            return o;
        }
        let exact = |h: &Hotkey| h.key.is_some() && h.key == key && mods_before == h.mods;
        let ev = if exact(&b.hands_free) {
            Some(HotkeyEv::HandsFree)
        } else if exact(&b.add_rule) {
            Some(HotkeyEv::AddRule)
        } else if f.active && exact(&b.cancel) {
            Some(HotkeyEv::Cancel)
        } else {
            None
        };
        match ev {
            Some(e) => {
                self.mark_swallowed(vk);
                o.events.push(e);
                o.swallow = true;
                o.mask = mods_before.meta || mods_before.alt;
            }
            None => o.user_input = true,
        }
        o
    }

    fn up(&mut self, b: &HotkeyCfg, vk: u16, input: Input, f: Flags) -> Outcome {
        let mut o = Outcome::default();
        let Some(i) = self.held.iter().position(|h| h.vk == vk) else {
            // A release we never saw pressed (or already reconciled away): not ours.
            return o;
        };
        let h = self.held.remove(i);
        o.swallow = h.swallowed;
        if f.recording {
            if self.held.is_empty() && self.rec.any {
                let hk = Hotkey { mods: self.rec.mods, key: self.rec.key };
                let valid = hk.key.is_some() || hk.mods.count() >= 2;
                o.events.push(HotkeyEv::Recorded(valid.then_some(hk)));
                self.rec = Rec { on: true, ..Default::default() };
            }
            return o;
        }
        match self.ptt {
            Some(Ptt::Key(k)) if k == vk => {
                self.ptt = None;
                o.events.push(HotkeyEv::PttUp);
            }
            Some(Ptt::Chord) if input.is_mod() && !subset(b.push_to_talk.mods, self.mods()) => {
                self.ptt = None;
                o.events.push(HotkeyEv::PttUp);
            }
            _ => {}
        }
        o
    }

    /// Compare with what Windows reports as physically held, and release keys
    /// whose release the hook missed. Swallowed keys are skipped: Windows never
    /// saw them go down, so it reports them up.
    pub fn reconcile(&mut self, b: &HotkeyCfg, now: u64, is_down: impl Fn(u16) -> bool, f: Flags) -> (Outcome, Vec<u16>) {
        let mut stale = Vec::new();
        for h in self.held.iter_mut() {
            if h.swallowed || now.saturating_sub(h.since) < MIN_HELD_MS {
                continue;
            }
            if is_down(h.vk) {
                h.missing_since = None;
            } else {
                let since = *h.missing_since.get_or_insert(now);
                if now.saturating_sub(since) >= STALE_MS {
                    stale.push(h.vk);
                }
            }
        }
        let mut o = Outcome::default();
        for vk in &stale {
            let input = classify(*vk, b);
            o.merge(self.up(b, *vk, input, f));
        }
        o.swallow = false;
        (o, stale)
    }
}

// ------------------------------------------------------------------ Windows hook

#[cfg(windows)]
pub use win::spawn;

#[cfg(windows)]
mod win {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::AtomicU32;
    use std::sync::OnceLock;

    use windows::Win32::Foundation::{CloseHandle, HANDLE, LPARAM, LRESULT, WPARAM};
    use windows::Win32::Security::{GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY};
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::System::SystemInformation::GetTickCount64;
    use windows::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, GetCurrentThreadId, OpenProcess, OpenProcessToken, SetThreadPriority, PROCESS_QUERY_LIMITED_INFORMATION,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    use windows::Win32::UI::Input::KeyboardAndMouse::*;
    use windows::Win32::UI::WindowsAndMessaging::*;

    static TX: OnceLock<Sender<Ev>> = OnceLock::new();
    static THREAD: AtomicU32 = AtomicU32::new(0);
    /// GetTickCount64 of the last event any of our hooks saw (including injected ones).
    static LAST_EVENT: AtomicU64 = AtomicU64::new(0);

    const WM_FLUSS_MASK: u32 = WM_APP + 1;
    const TIMER_MS: u32 = 50;
    /// Input Windows saw but our hooks didn't, for this long, means the hooks are gone.
    const HOOK_SILENT_MS: u64 = 1500;

    struct State {
        machine: Machine,
        kb: Option<HHOOK>,
        ms: Option<HHOOK>,
        last_health: u64,
        last_reinstall: u64,
        /// (pid, elevated) of the last foreground window checked.
        fg: (u32, bool),
        blocked_down: bool,
    }

    thread_local! {
        static ST: RefCell<State> = RefCell::new(State {
            machine: Machine::default(),
            kb: None,
            ms: None,
            last_health: 0,
            last_reinstall: 0,
            fg: (0, false),
            blocked_down: false,
        });
    }

    fn now() -> u64 {
        unsafe { GetTickCount64() }
    }

    pub fn spawn(tx: Sender<Ev>) {
        let _ = TX.set(tx);
        if crate::platform::headless() {
            log::info!("headless: no global shortcuts");
            return;
        }
        std::thread::Builder::new()
            .name("fluss-hotkeys".into())
            .spawn(|| unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
                THREAD.store(GetCurrentThreadId(), Ordering::SeqCst);
                // Make sure this thread has a message queue before anyone posts to it.
                let mut msg = MSG::default();
                let _ = PeekMessageW(&mut msg, None, 0, 0, PM_NOREMOVE);
                install();
                let _ = SetTimer(None, 0, TIMER_MS, None);
                while GetMessageW(&mut msg, None, 0, 0).as_bool() {
                    match msg.message {
                        WM_TIMER => on_timer(),
                        WM_FLUSS_MASK => send_mask(),
                        _ => {
                            let _ = TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }
                    }
                }
            })
            .expect("spawn hotkey thread");
    }

    fn install() {
        ST.with(|s| {
            let mut s = s.borrow_mut();
            unsafe {
                if let Some(h) = s.kb.take() {
                    let _ = UnhookWindowsHookEx(h);
                }
                if let Some(h) = s.ms.take() {
                    let _ = UnhookWindowsHookEx(h);
                }
                let hinst = GetModuleHandleW(None).ok().map(|h| h.into());
                match SetWindowsHookExW(WH_KEYBOARD_LL, Some(kb_proc), hinst, 0) {
                    Ok(h) => s.kb = Some(h),
                    Err(e) => log::error!("installing the keyboard hook failed: {e}"),
                }
                match SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hinst, 0) {
                    Ok(h) => s.ms = Some(h),
                    Err(e) => log::error!("installing the mouse hook failed: {e}"),
                }
            }
            LAST_EVENT.store(now(), Ordering::SeqCst);
        });
    }

    fn flags() -> Flags {
        Flags { active: ACTIVE.load(Ordering::Relaxed), recording: RECORDING.load(Ordering::SeqCst), paused: PAUSED.load(Ordering::Relaxed) }
    }

    fn async_down(vk: u16) -> bool {
        unsafe { (GetAsyncKeyState(vk as i32) as u16) & 0x8000 != 0 }
    }

    fn dispatch(m: &Machine, out: Outcome) {
        MODS_DOWN.store(mods_bits(m.mods()), Ordering::SeqCst);
        if out.user_input {
            bump_epoch();
        }
        if out.mask {
            // Never inject from inside the hook callback; the message loop does it next.
            unsafe {
                let _ = PostThreadMessageW(THREAD.load(Ordering::SeqCst), WM_FLUSS_MASK, WPARAM(0), LPARAM(0));
            }
        }
        if let Some(tx) = TX.get() {
            for e in out.events {
                let _ = tx.send(Ev::Hotkey(e));
            }
        }
    }

    /// Returns true to swallow the event.
    fn handle(vk: u16, down: bool, t: u64) -> bool {
        ST.with(|s| {
            let mut s = s.borrow_mut();
            let guard = BINDINGS.read();
            let Some(b) = guard.as_ref() else { return false };
            let f = flags();
            // A stale modifier must never combine with this key.
            let (mut out, stale) = s.machine.reconcile(b, t, async_down, f);
            let o = s.machine.on(b, vk, down, t, f);
            let swallow = o.swallow;
            if !o.events.is_empty() || !stale.is_empty() {
                trace_push(format!(
                    "{t} {} vk={vk:#04x} -> {:?}{}{}",
                    if down { "down" } else { "up  " },
                    o.events,
                    if swallow { " swallowed" } else { "" },
                    if stale.is_empty() { String::new() } else { format!(" (released stale {stale:02x?})") }
                ));
            } else {
                trace_push(format!("{t} {} vk={vk:#04x}", if down { "down" } else { "up  " }));
            }
            out.merge(o);
            drop(guard);
            dispatch(&s.machine, out);
            swallow
        })
    }

    fn on_timer() {
        let t = now();
        ST.with(|s| {
            let mut s = s.borrow_mut();
            if s.machine.held_count() > 0 {
                let guard = BINDINGS.read();
                if let Some(b) = guard.as_ref() {
                    let (out, stale) = s.machine.reconcile(b, t, async_down, flags());
                    if !stale.is_empty() {
                        log::info!("hotkeys: released keys whose release was missed: {stale:02x?}");
                        trace_push(format!("{t} reconcile: released {stale:02x?} -> {:?}", out.events));
                    }
                    drop(guard);
                    dispatch(&s.machine, out);
                }
            }
            check_blocked(&mut s);
            if t.saturating_sub(s.last_health) >= 1000 {
                s.last_health = t;
                check_health(&mut s, t);
            }
        });
    }

    /// Windows drops a low-level hook it considers too slow without telling the
    /// app. If input happened that our hooks never saw, install them again.
    fn check_health(s: &mut State, t: u64) {
        let mut li = LASTINPUTINFO { cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
        if !unsafe { GetLastInputInfo(&mut li) }.as_bool() {
            return;
        }
        let input_age = (t as u32).wrapping_sub(li.dwTime) as u64;
        let hook_age = t.saturating_sub(LAST_EVENT.load(Ordering::SeqCst));
        if hook_age <= input_age + HOOK_SILENT_MS {
            return;
        }
        // Apps running as administrator hide their input from us; that's expected.
        if foreground_elevated(s) {
            return;
        }
        if t.saturating_sub(s.last_reinstall) < 10_000 {
            return;
        }
        s.last_reinstall = t;
        log::warn!("hotkeys: the input hooks stopped receiving events ({hook_age} ms); installing them again");
        trace_push(format!("{t} hooks silent for {hook_age} ms: reinstalled"));
        // `install` borrows the state itself.
        let machine = std::mem::take(&mut s.machine);
        let kb = s.kb.take();
        let ms = s.ms.take();
        unsafe {
            if let Some(h) = kb {
                let _ = UnhookWindowsHookEx(h);
            }
            if let Some(h) = ms {
                let _ = UnhookWindowsHookEx(h);
            }
            let hinst = GetModuleHandleW(None).ok().map(|h| h.into());
            s.kb = SetWindowsHookExW(WH_KEYBOARD_LL, Some(kb_proc), hinst, 0).ok();
            s.ms = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_proc), hinst, 0).ok();
        }
        s.machine = machine;
        LAST_EVENT.store(t, Ordering::SeqCst);
    }

    fn self_elevated() -> bool {
        static E: OnceLock<bool> = OnceLock::new();
        *E.get_or_init(|| token_elevated(unsafe { GetCurrentProcess() }).unwrap_or(false))
    }

    fn token_elevated(process: HANDLE) -> Option<bool> {
        unsafe {
            let mut token = HANDLE::default();
            OpenProcessToken(process, TOKEN_QUERY, &mut token).ok()?;
            let mut e = TOKEN_ELEVATION::default();
            let mut len = 0u32;
            let ok = GetTokenInformation(token, TokenElevation, Some(&mut e as *mut _ as *mut _), std::mem::size_of::<TOKEN_ELEVATION>() as u32, &mut len).is_ok();
            let _ = CloseHandle(token);
            ok.then_some(e.TokenIsElevated != 0)
        }
    }

    /// Is the foreground window an app running as administrator (and we aren't)?
    fn foreground_elevated(s: &mut State) -> bool {
        if self_elevated() {
            return false;
        }
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_invalid() {
                return false;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 {
                return false;
            }
            if s.fg.0 == pid {
                return s.fg.1;
            }
            let elevated = match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                Ok(h) => {
                    // A token we may not even query belongs to a more privileged process.
                    let e = token_elevated(h).unwrap_or(true);
                    let _ = CloseHandle(h);
                    e
                }
                Err(_) => false,
            };
            s.fg = (pid, elevated);
            elevated
        }
    }

    /// The hook can't see keys pressed in an elevated app, but Windows still
    /// reports them as held: notice push-to-talk there and say why nothing happens.
    fn check_blocked(s: &mut State) {
        let guard = BINDINGS.read();
        let Some(b) = guard.as_ref() else { return };
        let ptt = b.push_to_talk;
        drop(guard);
        let mods_held = |m: Mods| {
            (!m.ctrl || async_down(0x11)) && (!m.shift || async_down(0x10)) && (!m.alt || async_down(0x12)) && (!m.meta || async_down(0x5B) || async_down(0x5C))
        };
        let key_held = match ptt.key {
            Some(k) => key_vk(k).is_some_and(async_down),
            None => true,
        };
        // Cheap test first: is the shortcut held at all?
        let held = mods_held(ptt.mods) && key_held && (ptt.key.is_some() || ptt.mods.count() >= 2);
        if !held {
            s.blocked_down = false;
            return;
        }
        if s.blocked_down || s.machine.ptt_active() || !foreground_elevated(s) {
            return;
        }
        s.blocked_down = true;
        trace_push(format!("{} push-to-talk held in an elevated app", now()));
        if let Some(tx) = TX.get() {
            let _ = tx.send(Ev::Hotkey(HotkeyEv::Blocked));
        }
    }

    pub fn send_mask() {
        let ev = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: VIRTUAL_KEY(0xE8), dwExtraInfo: OWN_INPUT, ..Default::default() } },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: VIRTUAL_KEY(0xE8), dwFlags: KEYEVENTF_KEYUP, dwExtraInfo: OWN_INPUT, ..Default::default() } },
            },
        ];
        unsafe {
            SendInput(&ev, std::mem::size_of::<INPUT>() as i32);
        }
    }

    unsafe extern "system" fn kb_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code == HC_ACTION as i32 {
            let k = &*(lparam.0 as *const KBDLLHOOKSTRUCT);
            let t = now();
            LAST_EVENT.store(t, Ordering::Relaxed);
            let own = k.dwExtraInfo == OWN_INPUT || k.vkCode == 0xE8;
            if !own && k.vkCode < 0x100 {
                let down = k.flags.0 & LLKHF_UP.0 == 0;
                if handle(k.vkCode as u16, down, t) {
                    return LRESULT(1);
                }
            }
        }
        CallNextHookEx(None, code, wparam, lparam)
    }

    unsafe extern "system" fn mouse_proc(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if code == HC_ACTION as i32 {
            let m = &*(lparam.0 as *const MSLLHOOKSTRUCT);
            let t = now();
            LAST_EVENT.store(t, Ordering::Relaxed);
            if m.dwExtraInfo != OWN_INPUT {
                let msg = wparam.0 as u32;
                let xbutton = (m.mouseData >> 16) & 0xffff;
                let (key, down) = match msg {
                    WM_XBUTTONDOWN | WM_XBUTTONUP => (Some(if xbutton == 1 { Key::Mouse4 } else { Key::Mouse5 }), msg == WM_XBUTTONDOWN),
                    WM_MBUTTONDOWN | WM_MBUTTONUP => (Some(Key::MouseMiddle), msg == WM_MBUTTONDOWN),
                    WM_LBUTTONDOWN | WM_RBUTTONDOWN => {
                        bump_epoch();
                        (None, true)
                    }
                    _ => (None, false),
                };
                if let Some(k) = key {
                    let bound = {
                        let g = BINDINGS.read();
                        g.as_ref().is_some_and(|b| [b.push_to_talk.key, b.hands_free.key, b.add_rule.key, b.cancel.key].contains(&Some(k)))
                    };
                    if bound || RECORDING.load(Ordering::SeqCst) {
                        if handle(key_vk(k).unwrap_or(0), down, t) {
                            return LRESULT(1);
                        }
                    } else if down {
                        bump_epoch();
                    }
                }
            }
        }
        CallNextHookEx(None, code, wparam, lparam)
    }
}

#[cfg(not(windows))]
pub fn spawn(_tx: Sender<Ev>) {
    log::warn!("global shortcuts are not implemented on this platform yet");
}

#[cfg(test)]
mod tests {
    use super::*;

    const LCTRL: u16 = 0xA2;
    const RCTRL: u16 = 0xA3;
    const LWIN: u16 = 0x5B;
    const LSHIFT: u16 = 0xA0;
    const SPACE: u16 = 0x20;
    const R: u16 = 0x52;
    const A: u16 = 0x41;
    const ESC: u16 = 0x1B;
    const LEFT: u16 = 0x25;
    const F9: u16 = 0x78;

    fn cfg() -> HotkeyCfg {
        HotkeyCfg::default()
    }

    struct T {
        m: Machine,
        b: HotkeyCfg,
        t: u64,
        f: Flags,
    }

    impl T {
        fn new() -> Self {
            Self { m: Machine::default(), b: cfg(), t: 1000, f: Flags::default() }
        }
        fn with(b: HotkeyCfg) -> Self {
            Self { b, ..Self::new() }
        }
        fn dn(&mut self, vk: u16) -> Outcome {
            self.t += 30;
            self.m.on(&self.b, vk, true, self.t, self.f)
        }
        fn up(&mut self, vk: u16) -> Outcome {
            self.t += 30;
            self.m.on(&self.b, vk, false, self.t, self.f)
        }
        /// Let time pass and reconcile against a keyboard where only `held` is down.
        fn settle(&mut self, held: &[u16], ms: u64) -> Outcome {
            let mut all = Outcome::default();
            let end = self.t + ms;
            while self.t < end {
                self.t += 50;
                let (o, _) = self.m.reconcile(&self.b, self.t, |vk| held.contains(&vk), self.f);
                all.merge(o);
            }
            all
        }
    }

    #[test]
    fn ctrl_win_hold_and_release_both_orders() {
        let mut t = T::new();
        assert!(t.dn(LCTRL).events.is_empty());
        let o = t.dn(LWIN);
        assert_eq!(o.events, vec![HotkeyEv::PttDown]);
        assert!(o.mask && !o.swallow);
        assert!(t.dn(LWIN).events.is_empty(), "auto-repeat does nothing");
        assert_eq!(t.up(LWIN).events, vec![HotkeyEv::PttUp]);
        assert!(t.up(LCTRL).events.is_empty());

        t.dn(LWIN);
        assert_eq!(t.dn(LCTRL).events, vec![HotkeyEv::PttDown]);
        assert_eq!(t.up(LCTRL).events, vec![HotkeyEv::PttUp]);
        assert!(t.up(LWIN).events.is_empty());
        assert_eq!(t.m.held_count(), 0);
    }

    #[test]
    fn left_and_right_ctrl_are_tracked_apart() {
        let mut t = T::new();
        t.dn(LCTRL);
        t.dn(RCTRL);
        assert_eq!(t.dn(LWIN).events, vec![HotkeyEv::PttDown]);
        assert!(t.up(RCTRL).events.is_empty(), "left Ctrl still held");
        assert_eq!(t.up(LCTRL).events, vec![HotkeyEv::PttUp]);
    }

    #[test]
    fn space_while_holding_goes_hands_free_and_is_swallowed() {
        let mut t = T::new();
        t.dn(LWIN);
        t.dn(LCTRL);
        let o = t.dn(SPACE);
        assert_eq!(o.events, vec![HotkeyEv::HandsFreeHeld]);
        assert!(o.swallow);
        assert!(t.dn(SPACE).swallow, "repeat swallowed too");
        assert!(t.up(SPACE).swallow);
        let o = t.dn(R);
        assert_eq!(o.events, vec![HotkeyEv::AddRule]);
        assert!(o.swallow);
    }

    #[test]
    fn extra_modifier_is_not_our_shortcut() {
        let mut t = T::new();
        t.dn(LCTRL);
        t.dn(LWIN);
        assert_eq!(t.dn(LSHIFT).events, vec![HotkeyEv::OtherKey]);
        let o = t.dn(R);
        assert_eq!(o.events, vec![HotkeyEv::OtherKey], "Ctrl+Win+Shift+R is not Ctrl+Win+R");
        assert!(!o.swallow);
    }

    #[test]
    fn system_shortcut_reports_other_key() {
        let mut t = T::new();
        t.dn(LCTRL);
        t.dn(LWIN);
        let o = t.dn(LEFT);
        assert_eq!(o.events, vec![HotkeyEv::OtherKey]);
        assert!(!o.swallow);
    }

    #[test]
    fn lost_releases_never_leave_phantom_modifiers() {
        // Ctrl+Win, then the releases go to the lock screen (Win+L) and never reach us.
        let mut t = T::new();
        t.dn(LCTRL);
        assert_eq!(t.dn(LWIN).events, vec![HotkeyEv::PttDown]);
        // Windows reports nothing held any more: the hold ends by itself.
        let o = t.settle(&[], 600);
        assert_eq!(o.events, vec![HotkeyEv::PttUp]);
        assert_eq!(t.m.held_count(), 0);
        // A lone Space or R is plain typing again.
        let o = t.dn(SPACE);
        assert!(o.events.is_empty() && !o.swallow && o.user_input);
        t.up(SPACE);
        let o = t.dn(R);
        assert!(o.events.is_empty() && !o.swallow);
        t.up(R);
        // And a lone Win press is not push-to-talk.
        assert!(t.dn(LWIN).events.is_empty());
    }

    #[test]
    fn phantom_modifier_is_dropped_even_between_timer_ticks() {
        let mut t = T::new();
        t.dn(LWIN); // release lost
        t.t += 1000;
        // The next event reconciles first (the hook does this before every key).
        let (o, stale) = t.m.reconcile(&t.b, t.t, |_| false, t.f);
        assert!(o.events.is_empty() && stale.is_empty(), "first sighting only starts the grace period");
        t.t += STALE_MS;
        let (_, stale) = t.m.reconcile(&t.b, t.t, |_| false, t.f);
        assert_eq!(stale, vec![LWIN]);
        assert!(t.dn(LCTRL).events.is_empty(), "Ctrl alone is not Ctrl+Win");
    }

    #[test]
    fn keys_really_held_are_never_reconciled_away() {
        let mut t = T::new();
        t.dn(LCTRL);
        t.dn(LWIN);
        let o = t.settle(&[LCTRL, LWIN], 5000);
        assert!(o.events.is_empty());
        assert!(t.m.ptt_active());
        // Fresh keys are left alone even if Windows hasn't caught up yet.
        t.dn(SPACE);
        let (o, stale) = t.m.reconcile(&t.b, t.t + 10, |vk| vk != SPACE, t.f);
        assert!(o.events.is_empty() && stale.is_empty());
    }

    #[test]
    fn swallowed_keys_are_not_reconciled() {
        let mut b = cfg();
        b.push_to_talk = Hotkey::parse("F9").unwrap();
        let mut t = T::with(b);
        assert_eq!(t.dn(F9).events, vec![HotkeyEv::PttDown]);
        // Windows never saw F9 go down (we swallowed it), so it reports it up.
        assert!(t.settle(&[], 2000).events.is_empty());
        assert_eq!(t.up(F9).events, vec![HotkeyEv::PttUp]);
    }

    #[test]
    fn lost_release_of_a_swallowed_key_heals_on_the_next_press() {
        let mut t = T::new();
        t.dn(LCTRL);
        t.dn(LWIN);
        assert_eq!(t.dn(SPACE).events, vec![HotkeyEv::HandsFreeHeld]);
        t.up(LWIN);
        t.up(LCTRL);
        // Space's release is lost. It can't be reconciled (Windows never saw it go down)...
        t.settle(&[], 2000);
        // ...but a later Space is plainly a new press: typed, not swallowed.
        let o = t.dn(SPACE);
        assert!(!o.swallow && o.events.is_empty() && o.user_input);
        t.up(SPACE);
        // And the chord still works.
        t.dn(LCTRL);
        assert_eq!(t.dn(LWIN).events, vec![HotkeyEv::PttDown]);
    }

    #[test]
    fn key_ptt_and_hands_free_key_while_held() {
        let mut b = cfg();
        b.push_to_talk = Hotkey::parse("F9").unwrap();
        let mut t = T::with(b);
        let o = t.dn(F9);
        assert!(o.swallow);
        assert_eq!(t.dn(SPACE).events, vec![HotkeyEv::HandsFreeHeld]);
        t.up(SPACE);
        assert_eq!(t.up(F9).events, vec![HotkeyEv::PttUp]);
    }

    #[test]
    fn plain_typing_bumps_input_and_escape_only_when_active() {
        let mut t = T::new();
        let o = t.dn(A);
        assert!(o.user_input && !o.swallow && o.events.is_empty());
        t.up(A);
        let o = t.dn(ESC);
        assert!(!o.swallow && o.events.is_empty());
        t.up(ESC);
        t.f.active = true;
        let o = t.dn(ESC);
        assert!(o.swallow);
        assert_eq!(o.events, vec![HotkeyEv::Cancel]);
    }

    #[test]
    fn a_held_letter_blocks_the_chord() {
        let mut t = T::new();
        t.dn(A);
        t.dn(LCTRL);
        assert!(t.dn(LWIN).events.is_empty());
    }

    #[test]
    fn quick_succession_pairs_up() {
        let mut t = T::new();
        let mut evs = Vec::new();
        for _ in 0..5 {
            evs.extend(t.dn(LCTRL).events);
            evs.extend(t.dn(LWIN).events);
            evs.extend(t.up(LWIN).events);
            evs.extend(t.up(LCTRL).events);
        }
        let want: Vec<_> = (0..5).flat_map(|_| [HotkeyEv::PttDown, HotkeyEv::PttUp]).collect();
        assert_eq!(evs, want);
        assert_eq!(t.m.held_count(), 0);
    }

    #[test]
    fn standalone_hands_free_binding() {
        let mut b = cfg();
        b.hands_free = Hotkey::parse("F10").unwrap();
        let mut t = T::with(b);
        let o = t.dn(0x79);
        assert_eq!(o.events, vec![HotkeyEv::HandsFree]);
        assert!(o.swallow);
    }

    #[test]
    fn paused_tracks_state_but_does_nothing() {
        let mut t = T::new();
        t.f.paused = true;
        t.dn(LCTRL);
        let o = t.dn(LWIN);
        assert!(o.events.is_empty() && !o.swallow);
        let o = t.dn(SPACE);
        assert!(o.events.is_empty() && !o.swallow);
        t.up(SPACE);
        t.up(LWIN);
        t.up(LCTRL);
        assert_eq!(t.m.held_count(), 0);
        t.f.paused = false;
        t.dn(LCTRL);
        assert_eq!(t.dn(LWIN).events, vec![HotkeyEv::PttDown]);
    }

    #[test]
    fn recording_captures_combo() {
        let mut t = T::new();
        t.f.recording = true;
        assert!(t.dn(LCTRL).swallow);
        t.dn(LSHIFT);
        t.dn(0x44);
        t.up(0x44);
        t.up(LSHIFT);
        let o = t.up(LCTRL);
        assert_eq!(o.events, vec![HotkeyEv::Recorded(Some(Hotkey::parse("Ctrl+Shift+D").unwrap()))]);
        t.dn(LCTRL);
        let o = t.up(LCTRL);
        assert_eq!(o.events, vec![HotkeyEv::Recorded(None)], "a lone modifier is not valid");
        // Leaving record mode starts clean.
        t.f.recording = false;
        t.dn(LCTRL);
        assert_eq!(t.dn(LWIN).events, vec![HotkeyEv::PttDown]);
    }

    #[test]
    fn mouse_button_ptt() {
        let mut b = cfg();
        b.push_to_talk = Hotkey::parse("Mouse4").unwrap();
        let mut t = T::with(b);
        let vk = key_vk(Key::Mouse4).unwrap();
        assert_eq!(t.dn(vk).events, vec![HotkeyEv::PttDown]);
        assert_eq!(t.up(vk).events, vec![HotkeyEv::PttUp]);
    }

    #[test]
    fn key_codes_round_trip() {
        let b = cfg();
        for k in [Key::Space, Key::F(9), Key::F(24), Key::Char('R'), Key::Char('7'), Key::Mouse5, Key::Escape, Key::Slash] {
            assert_eq!(classify(key_vk(k).unwrap(), &b), Input::Key(k));
        }
    }

    #[test]
    fn random_sequences_always_return_to_idle() {
        // Any mix of presses, releases and lost releases ends idle once Windows says nothing is held.
        let keys = [LCTRL, RCTRL, LWIN, LSHIFT, SPACE, R, A, ESC, LEFT, F9];
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let mut t = T::new();
            t.f.active = rnd() % 2 == 0;
            let mut down: Vec<u16> = Vec::new();
            let (mut ptt_down, mut ptt_up) = (0, 0);
            for _ in 0..60 {
                let k = keys[(rnd() % keys.len() as u64) as usize];
                let o = if down.contains(&k) {
                    down.retain(|x| *x != k);
                    if rnd() % 5 == 0 {
                        continue; // this release is lost
                    }
                    t.up(k)
                } else {
                    down.push(k);
                    t.dn(k)
                };
                ptt_down += o.events.iter().filter(|e| **e == HotkeyEv::PttDown).count();
                ptt_up += o.events.iter().filter(|e| **e == HotkeyEv::PttUp).count();
            }
            // Release everything still held, then let reconciliation catch the lost ones.
            for k in down.clone() {
                ptt_up += t.up(k).events.iter().filter(|e| **e == HotkeyEv::PttUp).count();
            }
            let o = t.settle(&[], 1000);
            ptt_up += o.events.iter().filter(|e| **e == HotkeyEv::PttUp).count();
            // Swallowed keys can't be reconciled; release those for real.
            assert!(!t.m.ptt_active(), "push-to-talk stuck");
            assert_eq!(ptt_down, ptt_up, "every PttDown has exactly one PttUp");
        }
    }
}
