//! transcribe.cpp (ggml) through its C API: Cohere Transcribe 2, and the
//! hands-free turn models (Silero VAD, Smart Turn v3.2).
//!
//! The library is the prebuilt package from transcribe.cpp's GitHub release
//! (CPU tiers for every x86 generation plus Vulkan for GPUs), downloaded with
//! the model and loaded at runtime, so Fluss itself stays small and a machine
//! without the model never loads it. The C structs below mirror the release's
//! header (ABI hash pinned in [`HEADER_HASH`]); every one is checked against the
//! library's own size before use, and the version must match exactly.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Result};
use fluss_core::config::Device;
use fluss_core::text::{Transcript, Word};

use super::{DecodeOpts, Engine, EngineSpec};

pub const RUNTIME_VERSION: &str = "0.6.0";
/// `include/transcribe.abihash` of that release.
pub const HEADER_HASH: &str = "bbf5386cbd965136";

/// A file Fluss downloads: where from, where to, and what it must hash to.
#[derive(Debug, Clone, Copy)]
pub struct Asset {
    pub url: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
    pub bytes: u64,
}

#[cfg(windows)]
pub const RUNTIME: Asset = Asset {
    url: "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz",
    file: "transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz",
    sha256: "d30604227513b5b6545544940806379b5d4e2349efd47265d4db6611cdab453f",
    bytes: 18_044_508,
};
#[cfg(target_os = "macos")]
pub const RUNTIME: Asset = Asset {
    url: "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-macos-arm64-metal.tar.gz",
    file: "transcribe-native-0.6.0-macos-arm64-metal.tar.gz",
    sha256: "",
    bytes: 2_823_711,
};
#[cfg(all(unix, not(target_os = "macos")))]
pub const RUNTIME: Asset = Asset {
    url: "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-linux-x86_64-cpu-vulkan.tar.gz",
    file: "transcribe-native-0.6.0-linux-x86_64-cpu-vulkan.tar.gz",
    sha256: "",
    bytes: 22_614_272,
};

/// The speech models, by catalog id.
pub fn model_asset(id: &str) -> Option<Asset> {
    Some(match id {
        "cohere-transcribe-2" => Asset {
            url: "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/main/cohere-transcribe-2.0-Q8_0.gguf",
            file: "cohere-transcribe-2.0-Q8_0.gguf",
            sha256: "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca",
            bytes: 2_352_361_856,
        },
        "cohere-transcribe-2-nano" => Asset {
            url: "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/main/cohere-transcribe-2.0-nano-Q8_0.gguf",
            file: "cohere-transcribe-2.0-nano-Q8_0.gguf",
            sha256: "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
            bytes: 527_797_280,
        },
        _ => return None,
    })
}

pub const VAD_MODEL: Asset = Asset {
    url: "https://huggingface.co/handy-computer/silero-vad-v6.2-gguf/resolve/main/silero-vad-v6.2-F32.gguf",
    file: "silero-vad-v6.2-F32.gguf",
    sha256: "0d871a800c420fdd5d1b17a3aea4296d1c39608f0ff4a9295eb76457eb1c88e6",
    bytes: 1_241_056,
};

pub const TURN_MODEL: Asset = Asset {
    url: "https://huggingface.co/handy-computer/smart-turn-v3.2-gguf/resolve/main/smart-turn-v3.2-F32.gguf",
    file: "smart-turn-v3.2-F32.gguf",
    sha256: "7c3d8410ed81d11380e47eb8bde21b8277573f36827f09ed841b62cce9e4135d",
    bytes: 32_075_328,
};

pub fn runtime_dir() -> PathBuf {
    fluss_core::paths::runtime_dir().join(format!("transcribe-{RUNTIME_VERSION}"))
}

fn lib_name() -> &'static str {
    if cfg!(windows) {
        "transcribe.dll"
    } else if cfg!(target_os = "macos") {
        "libtranscribe.dylib"
    } else {
        "libtranscribe.so"
    }
}

pub fn runtime_installed() -> bool {
    runtime_dir().join(lib_name()).exists()
}

pub fn models_dir() -> PathBuf {
    fluss_core::paths::models_dir().join("transcribe")
}

pub fn asset_path(a: &Asset) -> PathBuf {
    models_dir().join(a.file)
}

pub fn installed(id: &str) -> bool {
    runtime_installed() && model_asset(id).is_some_and(|a| asset_path(&a).exists())
}

pub fn turn_installed() -> bool {
    runtime_installed() && asset_path(&VAD_MODEL).exists() && asset_path(&TURN_MODEL).exists()
}

// ------------------------------------------------------------------ C ABI (transcribe.h 0.6.0)

type Status = u32;
const OK: Status = 0;
const ERR_OUTPUT_TRUNCATED: Status = 18;

const BACKEND_AUTO: u32 = 0;
const BACKEND_CPU: u32 = 1;
const BACKEND_VULKAN: u32 = 3;
const TIMESTAMPS_WORD: u32 = 3;
const STYLE_VERBATIM: u32 = 1;
const STYLE_CLEAN: u32 = 2;

#[repr(C)]
struct Opaque {
    _p: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ModelLoadParams {
    struct_size: u64,
    backend: u32,
    device: *mut Opaque,
    no_mmap: bool,
    metadata_only: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SessionParams {
    struct_size: u64,
    n_threads: c_int,
    kv_type: u32,
    n_ctx: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RunParams {
    struct_size: u64,
    task: u32,
    timestamps: u32,
    pnc: u32,
    itn: u32,
    diarize: u32,
    language: *const c_char,
    target_language: *const c_char,
    keep_special_tags: bool,
    family: *const c_void,
    spec_k_drafts: i32,
    vocabulary: *const *const c_char,
    n_vocabulary: i32,
    prompt: *const c_char,
    prefix: *const c_char,
    transcript_style: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WordC {
    struct_size: u64,
    t0_ms: i64,
    t1_ms: i64,
    seg_index: c_int,
    first_token: c_int,
    n_tokens: c_int,
    text: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceInfo {
    struct_size: u64,
    name: *const c_char,
    description: *const c_char,
    kind: *const c_char,
    device_id: *const c_char,
    memory_total: u64,
    memory_free: u64,
    device_type: u32,
    device_uuid: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VadInfo {
    struct_size: u64,
    sample_rate: i32,
    frame_samples: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ThreadsParams {
    struct_size: u64,
    n_threads: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VadResult {
    struct_size: u64,
    n_probs: i32,
    first_frame: i64,
    n_segments: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TurnParams {
    struct_size: u64,
    threshold: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TurnResult {
    struct_size: u64,
    p: f32,
    ended: bool,
    n_probs: i32,
    first_frame: i64,
    n_speech_probs: i32,
    speech_first_frame: i64,
}

// The layouts the release's own bindings assert (bindings/rust/sys).
const _: () = {
    assert!(std::mem::size_of::<ModelLoadParams>() == 32);
    assert!(std::mem::size_of::<SessionParams>() == 24);
    assert!(std::mem::size_of::<RunParams>() == 112);
    assert!(std::mem::size_of::<WordC>() == 48);
    assert!(std::mem::size_of::<DeviceInfo>() == 72);
    assert!(std::mem::size_of::<VadInfo>() == 16);
    assert!(std::mem::size_of::<ThreadsParams>() == 16);
    assert!(std::mem::size_of::<VadResult>() == 32);
    assert!(std::mem::size_of::<TurnParams>() == 16);
    assert!(std::mem::size_of::<TurnResult>() == 48);
};

// transcribe_abi_struct ids.
const ABI_MODEL_LOAD_PARAMS: u32 = 0;
const ABI_SESSION_PARAMS: u32 = 1;
const ABI_RUN_PARAMS: u32 = 2;
const ABI_WORD: u32 = 7;
const ABI_DEVICE_INFO: u32 = 13;
const ABI_VAD_INFO: u32 = 24;
const ABI_VAD_SESSION_PARAMS: u32 = 25;
const ABI_VAD_RESULT: u32 = 27;
const ABI_TURN_SESSION_PARAMS: u32 = 30;
const ABI_TURN_PARAMS: u32 = 31;
const ABI_TURN_RESULT: u32 = 32;

type LogCb = unsafe extern "C" fn(level: u32, msg: *const c_char, user: *mut c_void);

macro_rules! api {
    ($($name:ident : fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api {
            _lib: libloading::Library,
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }
        impl Api {
            unsafe fn resolve(lib: libloading::Library) -> Result<Self> {
                $(let $name = *lib
                    .get::<unsafe extern "C" fn($($arg),*) $(-> $ret)?>(concat!("transcribe_", stringify!($name), "\0").as_bytes())
                    .map_err(|e| anyhow!("{} is missing `transcribe_{}`: {e}", lib_name(), stringify!($name)))?;)*
                Ok(Self { _lib: lib, $($name,)* })
            }
        }
    };
}

api! {
    version: fn() -> *const c_char;
    status_string: fn(c_int) -> *const c_char;
    abi_struct_size: fn(u32) -> usize;
    log_set: fn(Option<LogCb>, *mut c_void);
    init_backends: fn(*const c_char) -> Status;
    model_load_params_init: fn(*mut ModelLoadParams);
    model_load_file: fn(*const c_char, *const ModelLoadParams, *mut *mut Opaque) -> Status;
    model_free: fn(*mut Opaque);
    model_device: fn(*const Opaque) -> *mut Opaque;
    device_info_init: fn(*mut DeviceInfo);
    device_get_info: fn(*mut Opaque, *mut DeviceInfo) -> Status;
    session_params_init: fn(*mut SessionParams);
    session_init: fn(*mut Opaque, *const SessionParams, *mut *mut Opaque) -> Status;
    session_free: fn(*mut Opaque);
    run_params_init: fn(*mut RunParams);
    run: fn(*mut Opaque, *const f32, c_int, *const RunParams) -> Status;
    full_text: fn(*const Opaque) -> *const c_char;
    n_words: fn(*const Opaque) -> c_int;
    word_init: fn(*mut WordC);
    get_word: fn(*const Opaque, c_int, *mut WordC) -> Status;
    vad_info_init: fn(*mut VadInfo);
    vad_get_info: fn(*const Opaque, *mut VadInfo) -> Status;
    vad_session_params_init: fn(*mut ThreadsParams);
    vad_session_init: fn(*mut Opaque, *const ThreadsParams, *mut *mut Opaque) -> Status;
    vad_session_free: fn(*mut Opaque);
    vad_stream_feed: fn(*mut Opaque, *const f32, c_int) -> Status;
    vad_stream_reset: fn(*mut Opaque);
    vad_result_init: fn(*mut VadResult);
    vad_get_result: fn(*const Opaque, *mut VadResult) -> Status;
    vad_probs: fn(*const Opaque) -> *const f32;
    turn_session_params_init: fn(*mut ThreadsParams);
    turn_session_init: fn(*mut Opaque, *const ThreadsParams, *mut *mut Opaque) -> Status;
    turn_session_free: fn(*mut Opaque);
    turn_params_init: fn(*mut TurnParams);
    turn_run: fn(*mut Opaque, *const f32, c_int, *const TurnParams) -> Status;
    turn_result_init: fn(*mut TurnResult);
    turn_get_result: fn(*const Opaque, *mut TurnResult) -> Status;
}

static API: OnceLock<Result<Api, String>> = OnceLock::new();

unsafe extern "C" fn on_log(level: u32, msg: *const c_char, _user: *mut c_void) {
    if msg.is_null() {
        return;
    }
    let m = CStr::from_ptr(msg).to_string_lossy();
    let m = m.trim_end();
    if m.is_empty() {
        return;
    }
    match level {
        2 => log::warn!("transcribe: {m}"),
        3 => log::error!("transcribe: {m}"),
        _ => log::debug!("transcribe: {m}"),
    }
}

fn api() -> Result<&'static Api> {
    API.get_or_init(|| load_api().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
}

fn load_api() -> Result<Api> {
    let dir = runtime_dir();
    let path = dir.join(lib_name());
    if !path.exists() {
        bail!("the transcribe.cpp runtime is not installed ({})", path.display());
    }
    // The package says which header it was built from; the structs below mirror that one.
    if let Ok(c) = std::fs::read_to_string(dir.join("contract.json")) {
        let hash = serde_json::from_str::<serde_json::Value>(&c).ok().and_then(|v| v["header_hash"].as_str().map(str::to_string));
        if let Some(h) = hash.filter(|h| h != HEADER_HASH) {
            bail!("the installed transcribe.cpp runtime was built from another header ({h}); reinstall the model");
        }
    }
    let lib = unsafe { open_library(&path)? };
    let api = unsafe { Api::resolve(lib)? };
    unsafe {
        let v = CStr::from_ptr((api.version)()).to_string_lossy().to_string();
        if v != RUNTIME_VERSION {
            bail!("transcribe.cpp {v} is installed, Fluss needs {RUNTIME_VERSION}");
        }
        let check = [
            (ABI_MODEL_LOAD_PARAMS, std::mem::size_of::<ModelLoadParams>(), "model load params"),
            (ABI_SESSION_PARAMS, std::mem::size_of::<SessionParams>(), "session params"),
            (ABI_RUN_PARAMS, std::mem::size_of::<RunParams>(), "run params"),
            (ABI_WORD, std::mem::size_of::<WordC>(), "word"),
            (ABI_DEVICE_INFO, std::mem::size_of::<DeviceInfo>(), "device info"),
            (ABI_VAD_INFO, std::mem::size_of::<VadInfo>(), "VAD info"),
            (ABI_VAD_SESSION_PARAMS, std::mem::size_of::<ThreadsParams>(), "VAD session params"),
            (ABI_VAD_RESULT, std::mem::size_of::<VadResult>(), "VAD result"),
            (ABI_TURN_SESSION_PARAMS, std::mem::size_of::<ThreadsParams>(), "turn session params"),
            (ABI_TURN_PARAMS, std::mem::size_of::<TurnParams>(), "turn params"),
            (ABI_TURN_RESULT, std::mem::size_of::<TurnResult>(), "turn result"),
        ];
        for (which, ours, what) in check {
            let theirs = (api.abi_struct_size)(which);
            if theirs != ours {
                bail!("transcribe.cpp ABI mismatch: {what} is {theirs} bytes, Fluss expects {ours}");
            }
        }
        (api.log_set)(Some(on_log), std::ptr::null_mut());
        let d = CString::new(dir.to_string_lossy().as_bytes())?;
        let st = (api.init_backends)(d.as_ptr());
        if st != OK {
            bail!("transcribe.cpp found no compute device: {}", status_text(&api, st));
        }
    }
    log::info!("transcribe.cpp {RUNTIME_VERSION} loaded from {}", dir.display());
    Ok(api)
}

#[cfg(windows)]
unsafe fn open_library(path: &Path) -> Result<libloading::Library> {
    // Resolve the ggml DLLs it links against from its own folder.
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    libloading::os::windows::Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH)
        .map(Into::into)
        .map_err(|e| anyhow!("loading {}: {e}", path.display()))
}

#[cfg(not(windows))]
unsafe fn open_library(path: &Path) -> Result<libloading::Library> {
    libloading::Library::new(path).map_err(|e| anyhow!("loading {}: {e}", path.display()))
}

fn status_text(api: &Api, st: Status) -> String {
    unsafe {
        let p = (api.status_string)(st as c_int);
        if p.is_null() {
            format!("status {st}")
        } else {
            CStr::from_ptr(p).to_string_lossy().to_string()
        }
    }
}

fn check(api: &Api, st: Status, what: &str) -> Result<()> {
    if st == OK {
        Ok(())
    } else {
        Err(anyhow!("{what}: {}", status_text(api, st)))
    }
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p).to_string_lossy().to_string() }
    }
}

fn path_c(p: &Path) -> Result<CString> {
    Ok(CString::new(p.to_string_lossy().as_bytes())?)
}

fn threads(n: u32) -> c_int {
    if n > 0 {
        n as c_int
    } else {
        0 // the library's default: the usable CPUs, at most 8
    }
}

struct Model(*mut Opaque);

impl Model {
    fn load(api: &Api, path: &Path, backend: u32) -> Result<Self> {
        let p = path_c(path)?;
        unsafe {
            let mut lp: ModelLoadParams = std::mem::zeroed();
            (api.model_load_params_init)(&mut lp);
            lp.backend = backend;
            let mut m = std::ptr::null_mut();
            check(api, (api.model_load_file)(p.as_ptr(), &lp, &mut m), &format!("loading {}", path.display()))?;
            Ok(Self(m))
        }
    }

    /// "GPU (Vulkan) · NVIDIA GeForce RTX 5090", "CPU".
    fn device(&self, api: &Api) -> String {
        unsafe {
            let d = (api.model_device)(self.0);
            if d.is_null() {
                return "CPU".into();
            }
            let mut info: DeviceInfo = std::mem::zeroed();
            (api.device_info_init)(&mut info);
            if (api.device_get_info)(d, &mut info) != OK {
                return "CPU".into();
            }
            let kind = cstr(info.kind);
            let desc = cstr(info.description);
            match kind.as_str() {
                "cpu" | "accel" | "" => "CPU".into(),
                k => {
                    let backend = match k {
                        "vulkan" => "Vulkan",
                        "metal" => "Metal",
                        "cuda" => "CUDA",
                        "rocm" => "ROCm",
                        _ => "GPU",
                    };
                    if desc.is_empty() {
                        format!("GPU ({backend})")
                    } else {
                        format!("GPU ({backend}) · {desc}")
                    }
                }
            }
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            unsafe { (api.model_free)(self.0) };
        }
    }
}

// The library allows a model and its sessions to be used from any one thread at a time.
unsafe impl Send for Model {}

// ------------------------------------------------------------------ ASR engine

/// Languages the Cohere Transcribe 2 family accepts; anything else runs in auto mode.
const COHERE_LANGS: &[&str] = &["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

pub struct Asr {
    // Field order matters: the session is freed before its model.
    session: AsrSession,
    _model: Model,
    device: String,
    memory_mb: u64,
}

struct AsrSession(*mut Opaque);
unsafe impl Send for AsrSession {}

impl Drop for AsrSession {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            unsafe { (api.session_free)(self.0) };
        }
    }
}

impl Asr {
    pub fn load(spec: &EngineSpec, progress: &dyn Fn(&str, Option<f32>)) -> Result<Self> {
        let asset = model_asset(&spec.id).ok_or_else(|| anyhow!("unknown model `{}`", spec.id))?;
        progress("Loading runtime", Some(0.05));
        let api = api()?;
        let path = asset_path(&asset);
        progress("Loading model", Some(0.15));
        let backend = match spec.device {
            Device::Auto => BACKEND_AUTO,
            Device::Gpu => BACKEND_VULKAN,
            Device::Cpu => BACKEND_CPU,
        };
        let model = match Model::load(api, &path, backend) {
            Ok(m) => m,
            Err(e) if spec.device == Device::Auto => {
                log::warn!("loading on the GPU failed ({e:#}); trying the CPU");
                Model::load(api, &path, BACKEND_CPU)?
            }
            Err(e) => return Err(e),
        };
        let device = model.device(api);
        let session = unsafe {
            let mut sp: SessionParams = std::mem::zeroed();
            (api.session_params_init)(&mut sp);
            sp.n_threads = threads(spec.threads);
            let mut s = std::ptr::null_mut();
            check(api, (api.session_init)(model.0, &sp, &mut s), "starting a session")?;
            AsrSession(s)
        };
        let memory_mb = fluss_core::models::find(&spec.id).map(|m| m.memory_mb as u64).unwrap_or(0);
        let mut me = Self { session, _model: model, device, memory_mb };
        progress("Warming up", Some(0.6));
        // The first run builds the compute graph; do it now, not on the first sentence.
        me.transcribe(&vec![0.0; 16_000], &DecodeOpts::default())?;
        if !me.device.starts_with("CPU") {
            // GPU kernels are compiled per input-size class the first time one is used
            // (the driver keeps them afterwards). Cover the classes dictation hits.
            let lengths = [0.6f32, 1.2, 2.3, 3.4, 5.1, 7.7, 11.5, 17.3, 26.0];
            for (i, secs) in lengths.iter().enumerate() {
                progress("Warming up", Some(0.6 + 0.4 * i as f32 / lengths.len() as f32));
                me.transcribe(&vec![0.0; (secs * 16_000.0) as usize], &DecodeOpts::default())?;
            }
        }
        Ok(me)
    }
}

impl Engine for Asr {
    fn transcribe(&mut self, pcm: &[f32], opts: &DecodeOpts) -> Result<Transcript> {
        if pcm.len() < 1600 {
            return Ok(Transcript::default());
        }
        let api = api()?;
        let lang = opts.language.as_deref().filter(|l| COHERE_LANGS.contains(l)).map(CString::new).transpose()?;
        let t0 = std::time::Instant::now();
        unsafe {
            let mut rp: RunParams = std::mem::zeroed();
            (api.run_params_init)(&mut rp);
            rp.timestamps = TIMESTAMPS_WORD;
            rp.language = lang.as_ref().map_or(std::ptr::null(), |c| c.as_ptr());
            rp.transcript_style = if opts.clean { STYLE_CLEAN } else { STYLE_VERBATIM };
            let st = (api.run)(self.session.0, pcm.as_ptr(), pcm.len() as c_int, &rp);
            if st == ERR_OUTPUT_TRUNCATED {
                log::warn!("transcribe: output truncated (the model looped); keeping what it wrote");
            } else {
                check(api, st, "transcribing")?;
            }
            let n = (api.n_words)(self.session.0).max(0);
            let mut words = Vec::with_capacity(n as usize);
            for i in 0..n {
                let mut w: WordC = std::mem::zeroed();
                (api.word_init)(&mut w);
                if (api.get_word)(self.session.0, i, &mut w) != OK {
                    continue;
                }
                let text = cstr(w.text);
                let text = text.trim();
                if text.is_empty() {
                    continue;
                }
                words.push(Word { text: text.to_string(), start: w.t0_ms as f32 / 1000.0, end: w.t1_ms.max(w.t0_ms) as f32 / 1000.0, conf: None });
            }
            let mut text = cstr((api.full_text)(self.session.0)).trim().to_string();
            if words.is_empty() && !text.is_empty() {
                // No timings (alignment failed on this piece): spread the words evenly.
                let dur = pcm.len() as f32 / 16_000.0;
                words = Transcript::from_text(&text, dur).words;
            } else if text.is_empty() {
                text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
            }
            log::debug!("transcribe: {:.1}s audio in {} ms on {}", pcm.len() as f32 / 16_000.0, t0.elapsed().as_millis(), self.device);
            Ok(Transcript { text, words })
        }
    }

    fn supports_previews(&self) -> bool {
        false
    }

    fn device(&self) -> String {
        self.device.clone()
    }

    fn memory_mb(&self) -> Option<u64> {
        (self.memory_mb > 0).then_some(self.memory_mb)
    }
}

// ------------------------------------------------------------------ VAD + end of turn

/// Silero VAD (streamed, 32 ms frames) and Smart Turn v3.2 (scores a turn's last 8 s).
pub struct TurnKit {
    vad: VadSession,
    turn: TurnSession,
    _vad_model: Model,
    _turn_model: Model,
    pub frame: usize,
}

struct VadSession(*mut Opaque);
unsafe impl Send for VadSession {}
impl Drop for VadSession {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            unsafe { (api.vad_session_free)(self.0) };
        }
    }
}

struct TurnSession(*mut Opaque);
unsafe impl Send for TurnSession {}
impl Drop for TurnSession {
    fn drop(&mut self) {
        if let Ok(api) = api() {
            unsafe { (api.turn_session_free)(self.0) };
        }
    }
}

impl TurnKit {
    pub fn load() -> Result<Self> {
        let api = api()?;
        // Both are small and validated on the CPU; keep them off the GPU the ASR model uses.
        let vad_model = Model::load(api, &asset_path(&VAD_MODEL), BACKEND_CPU)?;
        let turn_model = Model::load(api, &asset_path(&TURN_MODEL), BACKEND_CPU)?;
        unsafe {
            let mut info: VadInfo = std::mem::zeroed();
            (api.vad_info_init)(&mut info);
            check(api, (api.vad_get_info)(vad_model.0, &mut info), "VAD info")?;
            let frame = info.frame_samples.max(1) as usize;

            let mut p: ThreadsParams = std::mem::zeroed();
            (api.vad_session_params_init)(&mut p);
            p.n_threads = 1;
            let mut v = std::ptr::null_mut();
            check(api, (api.vad_session_init)(vad_model.0, &p, &mut v), "starting the VAD")?;
            let vad = VadSession(v);

            let mut p: ThreadsParams = std::mem::zeroed();
            (api.turn_session_params_init)(&mut p);
            p.n_threads = 2;
            let mut t = std::ptr::null_mut();
            check(api, (api.turn_session_init)(turn_model.0, &p, &mut t), "starting the turn model")?;
            let turn = TurnSession(t);
            Ok(Self { vad, turn, _vad_model: vad_model, _turn_model: turn_model, frame })
        }
    }

    pub fn reset(&mut self) {
        if let Ok(api) = api() {
            unsafe { (api.vad_stream_reset)(self.vad.0) };
        }
    }

    /// Feed audio; returns the speech probability of every frame completed by it.
    pub fn feed(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        let api = api()?;
        unsafe {
            check(api, (api.vad_stream_feed)(self.vad.0, pcm.as_ptr(), pcm.len() as c_int), "VAD")?;
            let mut r: VadResult = std::mem::zeroed();
            (api.vad_result_init)(&mut r);
            check(api, (api.vad_get_result)(self.vad.0, &mut r), "VAD result")?;
            let p = (api.vad_probs)(self.vad.0);
            if p.is_null() || r.n_probs <= 0 {
                return Ok(Vec::new());
            }
            Ok(std::slice::from_raw_parts(p, r.n_probs as usize).to_vec())
        }
    }

    /// Probability that the speaker has finished their turn.
    pub fn end_of_turn(&mut self, pcm: &[f32]) -> Result<f32> {
        let api = api()?;
        unsafe {
            let mut tp: TurnParams = std::mem::zeroed();
            (api.turn_params_init)(&mut tp);
            check(api, (api.turn_run)(self.turn.0, pcm.as_ptr(), pcm.len() as c_int, &tp), "turn model")?;
            let mut r: TurnResult = std::mem::zeroed();
            (api.turn_result_init)(&mut r);
            check(api, (api.turn_get_result)(self.turn.0, &mut r), "turn result")?;
            Ok(r.p)
        }
    }
}
