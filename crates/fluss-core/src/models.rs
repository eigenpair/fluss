//! The model catalog: what Fluss can run and how.

use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum EngineKind {
    /// Fermion Research Phonon, served by a managed `fermion serve` process.
    Phonon,
    /// NVIDIA Parakeet TDT 0.6B v3 via ONNX Runtime, in-process (GPU via DirectML/CoreML or CPU).
    Parakeet,
    /// A GGUF model run in-process by transcribe.cpp (ggml: CPU, or Vulkan/Metal GPUs).
    Transcribe,
    /// Any OpenAI-compatible transcription endpoint.
    Custom,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub vendor: &'static str,
    pub engine: EngineKind,
    pub tagline: &'static str,
    pub languages: &'static str,
    pub multilingual: bool,
    /// Approximate download size of the model itself.
    pub download_mb: u32,
    /// Approximate resident memory once loaded.
    pub memory_mb: u32,
    pub gpu: bool,
    pub recommended: bool,
    /// Engine-specific handle (Fermion alias / HF repo).
    pub source: &'static str,
    /// Language codes it understands (empty: whatever the server does).
    pub language_codes: &'static [&'static str],
    /// Shows text while you speak. Models without it transcribe when you let go,
    /// and hands-free cuts at the end of each turn.
    pub live_preview: bool,
    /// Can be nudged toward your dictionary words.
    pub hints: bool,
}

/// The 25 European languages of Phonon 2.5 and Parakeet v3.
const EU25: &[&str] = &[
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk",
];
/// Cohere Transcribe 2.
const COHERE14: &[&str] = &["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];

pub const CATALOG: &[ModelInfo] = &[
    ModelInfo {
        id: "phonon-2.5-en",
        name: "Phonon 2.5 English",
        vendor: "Fermion Research",
        engine: EngineKind::Phonon,
        tagline: "Tiny, fast and accurate. The best default for English.",
        languages: "English",
        multilingual: false,
        download_mb: 158,
        memory_mb: 1500,
        gpu: cfg!(target_os = "macos"),
        recommended: true,
        source: "phonon-2.5-en",
        language_codes: &["en"],
        live_preview: true,
        hints: true,
    },
    ModelInfo {
        id: "phonon-2.5",
        name: "Phonon 2.5 Multilingual",
        vendor: "Fermion Research",
        engine: EngineKind::Phonon,
        tagline: "25 European languages in the same tiny package.",
        languages: "25 languages (bg, cs, da, de, el, en, es, et, fi, fr, hr, hu, it, lt, lv, mt, nl, pl, pt, ro, ru, sk, sl, sv, uk)",
        multilingual: true,
        download_mb: 170,
        memory_mb: 1600,
        gpu: cfg!(target_os = "macos"),
        recommended: false,
        source: "phonon-2.5",
        language_codes: EU25,
        live_preview: true,
        hints: true,
    },
    ModelInfo {
        id: "parakeet-v3",
        name: "Parakeet TDT 0.6B v3",
        vendor: "NVIDIA",
        engine: EngineKind::Parakeet,
        tagline: "The full-size original. Runs on your GPU and stays in VRAM.",
        languages: "25 languages",
        multilingual: true,
        download_mb: 2560,
        memory_mb: 2600,
        gpu: cfg!(any(windows, target_os = "macos")),
        recommended: false,
        source: "istupakov/parakeet-tdt-0.6b-v3-onnx",
        language_codes: EU25,
        live_preview: true,
        hints: false,
    },
    ModelInfo {
        id: "cohere-transcribe-2",
        name: "Cohere Transcribe 2",
        vendor: "Cohere",
        engine: EngineKind::Transcribe,
        tagline: "The most accurate, in 14 languages including Chinese, Japanese and Arabic. Writes when you let go.",
        languages: "14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh)",
        multilingual: true,
        download_mb: 2290,
        memory_mb: 2600,
        gpu: cfg!(any(windows, target_os = "macos")),
        recommended: false,
        source: "handy-computer/cohere-transcribe-2.0-gguf",
        language_codes: COHERE14,
        live_preview: false,
        hints: false,
    },
    ModelInfo {
        id: "cohere-transcribe-2-nano",
        name: "Cohere Transcribe 2 Nano",
        vendor: "Cohere",
        engine: EngineKind::Transcribe,
        tagline: "Cohere's accuracy at a quarter of the size. Quick even without a GPU. Writes when you let go.",
        languages: "14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh)",
        multilingual: true,
        download_mb: 555,
        memory_mb: 900,
        gpu: cfg!(any(windows, target_os = "macos")),
        recommended: false,
        source: "handy-computer/cohere-transcribe-2.0-nano-gguf",
        language_codes: COHERE14,
        live_preview: false,
        hints: false,
    },
    ModelInfo {
        id: "custom",
        name: "Custom endpoint",
        vendor: "You",
        engine: EngineKind::Custom,
        tagline: "Any OpenAI-compatible /audio/transcriptions server, local or online.",
        languages: "Depends on the server",
        multilingual: true,
        download_mb: 0,
        memory_mb: 0,
        gpu: false,
        recommended: false,
        source: "",
        language_codes: &[],
        live_preview: true,
        hints: false,
    },
];

pub fn find(id: &str) -> Option<&'static ModelInfo> {
    CATALOG.iter().find(|m| m.id.eq_ignore_ascii_case(id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_consistent() {
        let mut ids: Vec<_> = CATALOG.iter().map(|m| m.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), CATALOG.len(), "duplicate ids");
        for m in CATALOG {
            assert_eq!(m.multilingual, m.language_codes.len() != 1, "{}", m.id);
        }
        assert!(!find("cohere-transcribe-2").unwrap().live_preview);
        assert_eq!(find("COHERE-TRANSCRIBE-2-NANO").unwrap().engine, EngineKind::Transcribe);
    }
}
