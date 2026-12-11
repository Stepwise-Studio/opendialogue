//! Speech engines: Parakeet TDT 0.6B v3 (ONNX int8, default) with
//! Whisper large-v3-turbo (whisper.cpp CUDA) as fallback.
//!
//! Selection: `NEVERLAND_ENGINE=parakeet|whisper` forces one; otherwise
//! Parakeet when its model dir exists, else Whisper. Explicit paths:
//! `NEVERLAND_PARAKEET_MODEL` (dir) and `NEVERLAND_WHISPER_MODEL` (.bin).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use parakeet_rs::{ParakeetTDT, TimestampMode, Transcriber};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[derive(Debug, Clone)]
pub struct OutSegment {
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

pub fn model_path() -> PathBuf {
    if let Some(p) = crate::store::env_or_legacy("OPENDIALOGUE_WHISPER_MODEL", "NEVERLAND_WHISPER_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    crate::store::data_dir().join("models/ggml-large-v3-turbo.bin")
}

/// Parakeet Unified English 0.6B (ONNX int8) model directory.
/// Override with `NEVERLAND_UNIFIED_MODEL`.
pub fn unified_path() -> PathBuf {
    if let Some(p) = crate::store::env_or_legacy("OPENDIALOGUE_UNIFIED_MODEL", "NEVERLAND_UNIFIED_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    crate::store::data_dir().join("models/parakeet-unified-en-0.6b-int8")
}

/// True when the unified streaming model files are present and
/// streaming has not been disabled (`NEVERLAND_STREAMING=0` or an
/// explicit batch engine in `NEVERLAND_ENGINE`).
pub fn unified_present() -> bool {
    if crate::store::env_or_legacy("OPENDIALOGUE_STREAMING", "NEVERLAND_STREAMING").map(|v| v == "0").unwrap_or(false) {
        return false;
    }
    let engine = crate::store::env_or_legacy("OPENDIALOGUE_ENGINE", "NEVERLAND_ENGINE").unwrap_or_default().to_lowercase();
    if engine == "parakeet" || engine == "whisper" {
        return false;
    }
    let dir = unified_path();
    dir.join("encoder.int8.onnx").exists() && dir.join("decoder_joint.int8.onnx").exists()
}

pub fn parakeet_dir() -> PathBuf {
    if let Some(p) = crate::store::env_or_legacy("OPENDIALOGUE_PARAKEET_MODEL", "NEVERLAND_PARAKEET_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    crate::store::data_dir().join("models/parakeet-tdt-0.6b-v3-int8")
}

/// Shared ONNX Runtime environment (must be built once per process).
pub(crate) fn ort_env() -> Result<parakeet_rs::ort::environment::Environment, String> {
    static ENV: std::sync::OnceLock<parakeet_rs::ort::environment::Environment> =
        std::sync::OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = parakeet_rs::ort::init()
        .build()
        .map_err(|e| format!("could not init ONNX Runtime: {e}"))?;
    let _ = ENV.set(env.clone());
    Ok(ENV.get().cloned().unwrap_or(env))
}

fn parakeet_present(dir: &Path) -> bool {
    dir.join("encoder-model.int8.onnx").exists() || dir.join("encoder-model.onnx").exists()
}

enum Inner {
    Whisper(WhisperContext),
    Parakeet(Mutex<ParakeetTDT>),
}

pub struct Engine {
    inner: Inner,
    threads: i32,
}

impl Engine {
    /// Load by path: a directory means Parakeet, a `.bin` file means Whisper.
    pub fn load(model: &Path) -> Result<Self, String> {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4);
        if model.is_dir() {
            let config =
                parakeet_rs::ExecutionConfig::new().with_environment(ort_env()?);
            let m = ParakeetTDT::from_pretrained(model, Some(config))
                .map_err(|e| format!("could not load parakeet model {}: {e}", model.display()))?;
            return Ok(Self {
                inner: Inner::Parakeet(Mutex::new(m)),
                threads,
            });
        }
        let path = model
            .to_str()
            .ok_or_else(|| "model path is not valid UTF-8".to_string())?;
        let ctx = WhisperContext::new_with_params(path, WhisperContextParameters::default())
            .map_err(|e| format!("could not load whisper model {path}: {e}"))?;
        Ok(Self {
            inner: Inner::Whisper(ctx),
            threads,
        })
    }

    /// Default selection: Parakeet when present (falling back to Whisper on
    /// load failure), otherwise Whisper. `NEVERLAND_ENGINE` overrides.
    pub fn load_default() -> Result<Self, String> {
        let force = crate::store::env_or_legacy("OPENDIALOGUE_ENGINE", "NEVERLAND_ENGINE").unwrap_or_default().to_lowercase();
        let pdir = parakeet_dir();
        let have_p = parakeet_present(&pdir);
        match force.as_str() {
            "whisper" => Self::load(&model_path()),
            "parakeet" => {
                if have_p {
                    Self::load(&pdir)
                } else {
                    Err(format!("parakeet model missing at {}", pdir.display()))
                }
            }
            _ => {
                if have_p {
                    match Self::load(&pdir) {
                        Ok(e) => Ok(e),
                        Err(err) => {
                            eprintln!("[engine] parakeet failed ({err}); falling back to whisper");
                            Self::load(&model_path())
                        }
                    }
                } else {
                    Self::load(&model_path())
                }
            }
        }
    }

    /// Transcribe 16 kHz mono f32 samples. Timestamps come back in seconds.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Vec<OutSegment>, String> {
        // Energy gate: Whisper hallucinates polite closings ("Thank you.")
        // on pure silence. If no 30 ms frame carries real energy, there is
        // nothing to transcribe — return empty without asking the model.
        let max_frame_rms = samples
            .chunks(480)
            .map(|f| {
                (f.iter().map(|s| s * s).sum::<f32>() / f.len().max(1) as f32).sqrt()
            })
            .fold(0.0f32, f32::max);
        if max_frame_rms < 0.004 {
            return Ok(Vec::new());
        }
        match &self.inner {
            Inner::Parakeet(model) => {
                let mut model = model
                    .lock()
                    .map_err(|_| "parakeet lock poisoned".to_string())?;
                let result = model
                    .transcribe_samples(
                        samples.to_vec(),
                        16000,
                        1,
                        Some(TimestampMode::Sentences),
                    )
                    .map_err(|e| format!("parakeet run failed: {e}"))?;
                let raw = result
                    .tokens
                    .iter()
                    .map(|t| (t.start as f64, t.end as f64, t.text.trim().to_string()))
                    .collect();
                return Ok(finish_segments(samples, raw));
            }
            Inner::Whisper(_) => {}
        }
        let ctx = match &self.inner {
            Inner::Whisper(c) => c,
            Inner::Parakeet(_) => unreachable!(),
        };
        let mut state = ctx
            .create_state()
            .map_err(|e| format!("could not create whisper state: {e}"))?;
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(self.threads);
        params.set_suppress_blank(true);
        params.set_suppress_nst(true);
        // Anti-hallucination: no temperature-fallback resampling (it invents
        // polite closings on tails), explicit default thresholds.
        params.set_temperature_inc(0.0);
        params.set_no_speech_thold(0.6);
        params.set_logprob_thold(-1.0);
        params.set_entropy_thold(2.4);
        // whisper.cpp rejects inputs under 1 s; pad short fragments (the
        // energy gate above already judged the original samples).
        let padded: Vec<f32>;
        let samples: &[f32] = if samples.len() < 32_000 {
            padded = {
                let mut v = samples.to_vec();
                v.resize(32_000, 0.0);
                v
            };
            &padded
        } else {
            samples
        };
        state
            .full(params, samples)
            .map_err(|e| format!("whisper run failed: {e}"))?;
        let n = state
            .full_n_segments()
            .map_err(|e| format!("could not read segment count: {e}"))?;
        let mut raw = Vec::new();
        for i in 0..n {
            let text = state
                .full_get_segment_text_lossy(i)
                .map_err(|e| format!("could not read segment {i}: {e}"))?
                .trim()
                .to_string();
            if text.is_empty() {
                continue;
            }
            let t0 = state.full_get_segment_t0(i).unwrap_or(0) as f64 / 100.0;
            let t1 = state.full_get_segment_t1(i).unwrap_or(0) as f64 / 100.0;
            raw.push((t0, t1, text));
        }
        Ok(finish_segments(samples, raw))
    }
}

/// Drop empty and near-silent segments (hallucinated tails), keep the rest.
fn finish_segments(samples: &[f32], raw: Vec<(f64, f64, String)>) -> Vec<OutSegment> {
    let mut out = Vec::new();
    for (t0, t1, text) in raw {
        if text.is_empty() {
            continue;
        }
        let s0 = ((t0 * 16000.0) as usize).min(samples.len());
        let s1 = ((t1 * 16000.0) as usize).min(samples.len());
        if s1 > s0 {
            let seg_max = samples[s0..s1]
                .chunks(480)
                .map(|f| {
                    (f.iter().map(|x| x * x).sum::<f32>() / f.len().max(1) as f32).sqrt()
                })
                .fold(0.0f32, f32::max);
            if seg_max < 0.004 {
                continue;
            }
        }
        out.push(OutSegment {
            start_secs: t0,
            end_secs: t1,
            text,
        });
    }
    out
}

pub fn diar_model_path() -> PathBuf {
    if let Some(p) = crate::store::env_or_legacy("OPENDIALOGUE_DIAR_MODEL", "NEVERLAND_DIAR_MODEL") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    crate::store::data_dir().join("models/nemotron3_diar_v3.onnx")
}

/// Streaming speaker diarization (Sortformer): labels who spoke in a
/// system-audio utterance. Speaker ids are assigned by first arrival and
/// stay consistent for the lifetime of the streaming state; reset it at
/// each meeting start.
pub struct Diarizer {
    inner: Mutex<parakeet_rs::sortformer::Sortformer>,
}

impl Diarizer {
    pub fn load_default() -> Result<Self, String> {
        let path = diar_model_path();
        if !path.exists() {
            return Err(format!("diarization model missing at {}", path.display()));
        }
        let config = parakeet_rs::ExecutionConfig::new().with_environment(ort_env()?);
        let mut d = parakeet_rs::sortformer::Sortformer::with_config(
            &path,
            Some(config),
            parakeet_rs::sortformer::DiarizationConfig::default(),
        )
        .map_err(|e| format!("could not load diarizer: {e}"))?;
        d.set_profile(parakeet_rs::sortformer::StreamingProfile::low_latency())
            .map_err(|e| format!("diarizer profile: {e}"))?;
        Ok(Self {
            inner: Mutex::new(d),
        })
    }

    pub fn reset(&self) {
        if let Ok(mut d) = self.inner.lock() {
            d.reset_state();
        }
    }

    /// Dominant speaker id for one utterance's samples, if any speech.
    pub fn speaker_for(&self, samples: &[f32]) -> Option<usize> {
        let mut d = self.inner.lock().ok()?;
        let mut totals: std::collections::HashMap<usize, u64> = Default::default();
        for chunk in samples.chunks(320) {
            for seg in d.feed(chunk).ok()? {
                *totals.entry(seg.speaker_id).or_default() += seg.end.saturating_sub(seg.start);
            }
        }
        totals.into_iter().max_by_key(|(_, v)| *v).map(|(id, _)| id)
    }
}

/// Read a WAV file of 16-bit PCM at any rate, downmixed to mono and
/// resampled to 16 kHz by sample selection (good enough for speech).
pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>, String> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("open wav: {e}"))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i32>()
            .map(|s| s.unwrap_or(0) as f32 / 32768.0)
            .collect(),
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .map(|s| s.unwrap_or(0.0))
            .collect(),
    };
    let mut mono: Vec<f32> = Vec::with_capacity(samples.len() / channels.max(1));
    for chunk in samples.chunks(channels.max(1)) {
        let sum: f32 = chunk.iter().sum();
        mono.push(sum / chunk.len() as f32);
    }
    let rate = spec.sample_rate;
    if rate == 16000 || rate == 0 {
        return Ok(mono);
    }
    let step = rate as f64 / 16000.0;
    let mut out = Vec::with_capacity((mono.len() as f64 / step) as usize);
    let mut i = 0.0f64;
    while (i as usize) < mono.len() {
        out.push(mono[i as usize]);
        i += step;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;

    #[test]
    #[serial]
    fn diarizer_tags_single_speaker_sample() {
        let sample = crate::store::data_dir().join("test-data/jfk.wav");
        if !diar_model_path().exists() || !sample.exists() {
            eprintln!("skipping: diarization model or sample not downloaded");
            return;
        }
        let samples = read_wav_16k_mono(&sample).expect("read sample wav");
        let started = std::time::Instant::now();
        let diarizer = Diarizer::load_default().expect("load diarizer");
        let who = diarizer.speaker_for(&samples);
        eprintln!("diarizer took {:?}; dominant speaker: {who:?}", started.elapsed());
        assert_eq!(who, Some(0));
    }

    #[test]
    #[serial]
    fn parakeet_transcribes_known_speech_sample() {
        let dir = parakeet_dir();
        let sample = crate::store::data_dir().join("test-data/jfk.wav");
        if !dir.join("encoder-model.int8.onnx").exists() || !sample.exists() {
            eprintln!("skipping: parakeet model or sample not downloaded");
            return;
        }
        let samples = read_wav_16k_mono(&sample).expect("read sample wav");
        let started = std::time::Instant::now();
        let engine = Engine::load(&dir).expect("load parakeet");
        let segs = engine.transcribe(&samples).expect("transcribe");
        let elapsed = started.elapsed();
        let text: String = segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("parakeet engine+transcribe took {elapsed:?}; text: {text}");
        assert!(
            text.to_lowercase().contains("ask not what your country can do for you"),
            "unexpected text: {text}"
        );
    }

    // Unified streaming model: offline file path and chunk-fed
    // streaming path must both recover the JFK sentence.
    #[test]
    #[serial]
    fn unified_transcribes_known_speech_sample() {
        let dir = unified_path();
        let sample = crate::store::data_dir().join("test-data/jfk.wav");
        if !unified_present() || !sample.exists() {
            eprintln!("skipping: unified model or sample not downloaded");
            return;
        }
        let exec = parakeet_rs::ExecutionConfig::new().with_environment(ort_env().unwrap());
        let mut u = parakeet_rs::ParakeetUnified::from_pretrained(&dir, Some(exec))
            .expect("load unified");
        // Streaming path: feed 512-sample frames like the live worker.
        let samples = read_wav_16k_mono(&sample).expect("read sample wav");
        for chunk in samples.chunks(512) {
            let _ = u.transcribe_chunk(chunk);
        }
        let _ = u.flush();
        let text = u.get_transcript();
        eprintln!("unified streaming text: {text}");
        assert!(
            text.to_lowercase().contains("ask not what your country can do for you"),
            "unexpected unified text: {text}"
        );
    }

    // The large model plus its buffers fill a 4 GB laptop GPU, so engine
    // tests must never hold two contexts at once.
    #[test]
    #[serial]
    fn transcribes_known_speech_sample() {
        let model = model_path();
        let sample = crate::store::data_dir().join("test-data/jfk.wav");
        if !model.exists() || !sample.exists() {
            eprintln!(
                "skipping: model ({}) or sample ({}) not downloaded",
                model.display(),
                sample.display()
            );
            return;
        }
        let samples = read_wav_16k_mono(&sample).expect("read sample wav");
        let started = std::time::Instant::now();
        let engine = Engine::load(&model).expect("load engine");
        let segs = engine.transcribe(&samples).expect("transcribe");
        let elapsed = started.elapsed();
        let text: String = segs
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!("engine+transcribe took {elapsed:?}; text: {text}");
        assert!(
            text.to_lowercase().contains("ask not"),
            "expected the JFK sample words, got: {text}"
        );
    }
}
