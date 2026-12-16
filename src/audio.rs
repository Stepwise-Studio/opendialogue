//! PipeWire capture via `pw-record`.
//!
//! Two WAV files per meeting: the microphone (default source, the user,
//! labelled "You") and the default sink's monitor (everyone else,
//! labelled "Others"). Recorded at 16 kHz mono — Whisper's native input —
//! at 32 KB/s per channel, six times smaller than 48 kHz stereo.
//! Streaming PCM for live levels comes in the transcription phase;
//! this module owns capture lifetimes.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct Recorder {
    mic: Child,
    sys: Child,
    started: Instant,
    dir: PathBuf,
}

/// Target string for `pw-cat --target`: the sink node's SERIAL (not its
/// node id — passing the id silently falls back to the default source),
/// falling back to the node name. Both come from `wpctl inspect`.
fn parse_sink_target(text: &str) -> Option<String> {
    let mut node_name: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        // wpctl marks the default node's key lines with a leading "* ".
        let line = trimmed.strip_prefix("* ").unwrap_or(trimmed);
        if let Some(rest) = line.strip_prefix("object.serial = \"") {
            let serial: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !serial.is_empty() {
                return Some(serial);
            }
        }
        if node_name.is_none() {
            if let Some(rest) = line.strip_prefix("node.name = \"") {
                let name: String = rest.chars().take_while(|c| *c != '"').collect();
                if !name.is_empty() {
                    node_name = Some(name);
                }
            }
        }
    }
    node_name
}

/// Capture target for the default audio sink's monitor port, via wpctl (Linux)
/// or default WASAPI output device name (Windows).
pub fn default_sink_target() -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        return host.default_output_device().and_then(|d| d.name().ok());
    }
    #[cfg(not(target_os = "windows"))]
    {
        let out = Command::new("wpctl")
            .args(["inspect", "@DEFAULT_AUDIO_SINK@"])
            .output()
            .ok()?;
        parse_sink_target(&String::from_utf8_lossy(&out.stdout))
    }
}

/// Human-readable names of the default source and sink, for the UI.
pub fn device_names() -> (String, String) {
    #[cfg(target_os = "windows")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let mic = host
            .default_input_device()
            .and_then(|d| d.name().ok())
            .unwrap_or_else(|| "Microphone".into());
        let sys = host
            .default_output_device()
            .and_then(|d| d.name().ok())
            .unwrap_or_else(|| "System audio".into());
        return (mic, sys);
    }
    #[cfg(not(target_os = "windows"))]
    {
        fn inspect(node: &str) -> Option<String> {
            let out = Command::new("wpctl")
                .args(["inspect", node])
                .output()
                .ok()?;
            let text = String::from_utf8_lossy(&out.stdout);
            for line in text.lines() {
                let line = line.trim();
                if let Some(rest) = line.strip_prefix("description = ") {
                    let name = rest.trim().trim_matches('"').to_string();
                    if !name.is_empty() {
                        return Some(name);
                    }
                }
            }
            None
        }
        (
            inspect("@DEFAULT_AUDIO_SOURCE@").unwrap_or_else(|| "Microphone".into()),
            inspect("@DEFAULT_AUDIO_SINK@").unwrap_or_else(|| "System audio".into()),
        )
    }
}

/// Capture target for the default audio source (microphone).
pub fn default_source_target() -> Option<String> {
    #[cfg(target_os = "windows")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        return host.default_input_device().and_then(|d| d.name().ok());
    }
    #[cfg(not(target_os = "windows"))]
    {
        let out = Command::new("wpctl")
            .args(["inspect", "@DEFAULT_AUDIO_SOURCE@"])
            .output()
            .ok()?;
        parse_sink_target(&String::from_utf8_lossy(&out.stdout))
    }
}

/// One selectable microphone source from `pw-dump`.
#[derive(Debug, Clone, PartialEq)]
pub struct MicSource {
    /// `object.serial` — the value `pw-cat --target` expects.
    pub serial: String,
    pub name: String,
    pub description: String,
}

/// Parse `pw-dump` JSON into microphone sources (Audio/Source nodes,
/// excluding sink monitors), deduped by serial, in dump order.
pub fn parse_mic_sources(dump_json: &str) -> Vec<MicSource> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(dump_json) else {
        return Vec::new();
    };
    let Some(nodes) = value.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<MicSource> = Vec::new();
    for node in nodes {
        if node.get("type").and_then(|t| t.as_str()) != Some("PipeWire:Interface:Node") {
            continue;
        }
        let Some(props) = node.pointer("/info/props") else {
            continue;
        };
        if props.get("media.class").and_then(|v| v.as_str()) != Some("Audio/Source") {
            continue;
        }
        let name = props
            .get("node.name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        if name.ends_with(".monitor") {
            continue;
        }
        let serial = match props.get("object.serial") {
            Some(v) => v
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| v.as_str().map(|s| s.to_string())),
            None => None,
        };
        let Some(serial) = serial.filter(|s| !s.is_empty()) else {
            continue;
        };
        if out.iter().any(|m| m.serial == serial) {
            continue;
        }
        let description = ["node.description", "device.description", "node.nick"]
            .iter()
            .filter_map(|k| props.get(*k).and_then(|v| v.as_str()))
            .next()
            .unwrap_or(&name)
            .to_string();
        out.push(MicSource {
            serial,
            name,
            description,
        });
    }
    out
}

/// Enumerate microphone sources. Empty when unavailable.
pub fn list_mic_sources() -> Vec<MicSource> {
    #[cfg(target_os = "windows")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let def_name = host.default_input_device().and_then(|d| d.name().ok());
        let Ok(devs) = host.input_devices() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for d in devs {
            if let Ok(name) = d.name() {
                let is_default = def_name.as_deref() == Some(name.as_str());
                out.push(MicSource {
                    serial: name.clone(),
                    name: name.clone(),
                    description: name,
                    is_default,
                });
            }
        }
        return out;
    }
    #[cfg(not(target_os = "windows"))]
    {
        let Ok(out) = Command::new("pw-dump").output() else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        parse_mic_sources(&String::from_utf8_lossy(&out.stdout))
    }
}

/// One selectable system-audio capture target from `pw-dump`.
/// `serial` is the value `pw-cat --target` expects.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemSource {
    pub serial: String,
    pub name: String,
    pub description: String,
    /// True for a `*.monitor` source node; false for a sink node
    /// (capturing a sink by serial captures its monitor port, which
    /// is how the default system capture has always worked).
    pub is_monitor: bool,
}

/// Parse `pw-dump` JSON into system-audio targets: every `Audio/Sink`
/// node, plus any `Audio/Source` node whose name ends in `.monitor`
/// and whose base sink is not already listed. Deduped by serial, in
/// dump order. Sinks are listed because PipeWire/WirePlumber here
/// does not expose monitor nodes while idle; a sink's serial is the
/// same `--target` mechanism `default_sink_target` uses.
pub fn parse_system_sources(dump_json: &str) -> Vec<SystemSource> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(dump_json) else {
        return Vec::new();
    };
    let Some(nodes) = value.as_array() else {
        return Vec::new();
    };
    let mut out: Vec<SystemSource> = Vec::new();
    for node in nodes {
        if node.get("type").and_then(|t| t.as_str()) != Some("PipeWire:Interface:Node") {
            continue;
        }
        let Some(props) = node.pointer("/info/props") else {
            continue;
        };
        let class = props.get("media.class").and_then(|v| v.as_str()).unwrap_or("");
        let name = props
            .get("node.name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let is_monitor = class == "Audio/Source" && name.ends_with(".monitor");
        if class != "Audio/Sink" && !is_monitor {
            continue;
        }
        if is_monitor {
            let base = name.strip_suffix(".monitor").unwrap_or(&name);
            if out.iter().any(|s| s.name == base) {
                continue;
            }
        }
        let serial = match props.get("object.serial") {
            Some(v) => v
                .as_u64()
                .map(|n| n.to_string())
                .or_else(|| v.as_str().map(|s| s.to_string())),
            None => None,
        };
        let Some(serial) = serial.filter(|s| !s.is_empty()) else {
            continue;
        };
        if out.iter().any(|m| m.serial == serial) {
            continue;
        }
        let description = ["node.description", "device.description", "node.nick"]
            .iter()
            .filter_map(|k| props.get(*k).and_then(|v| v.as_str()))
            .next()
            .unwrap_or(&name)
            .to_string();
        out.push(SystemSource {
            serial,
            name,
            description,
            is_monitor,
        });
    }
    out
}

/// Enumerate system-audio targets. Empty when unavailable.
pub fn list_system_sources() -> Vec<SystemSource> {
    #[cfg(target_os = "windows")]
    {
        use cpal::traits::{DeviceTrait, HostTrait};
        let host = cpal::default_host();
        let def_name = host.default_output_device().and_then(|d| d.name().ok());
        let Ok(devs) = host.output_devices() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for d in devs {
            if let Ok(name) = d.name() {
                let is_default = def_name.as_deref() == Some(name.as_str());
                out.push(SystemSource {
                    serial: name.clone(),
                    name: name.clone(),
                    description: name,
                    is_default,
                });
            }
        }
        return out;
    }
    #[cfg(not(target_os = "windows"))]
    {
        let Ok(out) = Command::new("pw-dump").output() else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        parse_system_sources(&String::from_utf8_lossy(&out.stdout))
    }
}

/// Capture target for the default system-audio source: the default
/// sink's serial (capturing it yields the sink's monitor feed).
pub fn default_system_target() -> Option<String> {
    default_sink_target()
}

fn sigint(child: &Child) {
    let _ = Command::new("kill")
        .args(["-INT", &child.id().to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

fn sig(child: &Child, name: &str) {
    let _ = Command::new("kill")
        .args([name, &child.id().to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

impl Recorder {
    pub fn start(dir: &Path) -> std::io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let mut mic = Command::new("pw-record")
            .args(["--rate", "16000", "--channels", "1"])
            .arg(dir.join("microphone.wav"))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;

        let mut sys_cmd = Command::new("pw-record");
        sys_cmd.args(["--rate", "16000", "--channels", "1"]);
        if let Some(target) = default_sink_target() {
            sys_cmd.arg("--target").arg(target);
        }
        let sys = match sys_cmd
            .arg(dir.join("system.wav"))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => child,
            Err(e) => {
                sigint(&mic);
                let _ = mic.try_wait();
                return Err(e);
            }
        };

        Ok(Self {
            mic,
            sys,
            started: Instant::now(),
            dir: dir.to_path_buf(),
        })
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// SIGINT both recorders so WAV headers finalise, then reap them.
    /// Returns the recorded duration in whole seconds.
    pub fn stop(mut self) -> u64 {
        sig(&self.mic, "-CONT");
        sig(&self.sys, "-CONT");
        sigint(&self.mic);
        sigint(&self.sys);
        let _ = self.mic.wait();
        let _ = self.sys.wait();
        self.started.elapsed().as_secs()
    }
}

// ===== Live streaming capture (phase 3) =====
// Raw PCM from pw-cat is segmented by a simple energy VAD into utterances.
// No audio is written to disk in this path: samples go straight to Whisper
// and are dropped after transcription.

pub struct Utterance {
    pub speaker: &'static str,
    pub start_secs: f64,
    pub samples: Vec<f32>,
}

const FRAME: usize = 512; // 32 ms at 16 kHz (Silero window)
// Adaptive energy VAD. The old fixed 0.02 RMS threshold missed quiet
// speech (soft onsets, distant mics) and chopped sentences at every
// unvoiced dip. Instead the onset threshold tracks a slow noise-floor
// estimate: onset = clamp(NOISE_MULT * floor, MIN_ONSET_RMS,
// MAX_ONSET_RMS). Once speech starts, a lower continue threshold
// (hysteresis) keeps tails and quiet phonemes inside the utterance.
const MIN_ONSET_RMS: f32 = 0.006;
const MAX_ONSET_RMS: f32 = 0.06;
const NOISE_MULT: f32 = 2.8;
const CONTINUE_FACTOR: f32 = 0.6;
const MIN_CONTINUE_RMS: f32 = 0.0035;
// Asymmetric EMA for the noise floor: fall fast toward quieter frames
// (track the valley), rise slowly so speech leakage barely lifts it.
const NOISE_ALPHA_DOWN: f32 = 0.04;
const NOISE_ALPHA_UP: f32 = 0.01;
// Require this many consecutive frames at/above the onset threshold
// before committing to speech; rejects single-frame clicks. Candidate
// frames are buffered in `pre`, so confirming speech backdates the
// utterance start and loses nothing.
const ONSET_FRAMES: usize = 3; // 90 ms
// Silence tolerated inside an utterance before it is closed: breaths
// and mid-sentence pauses (up to ~1.2 s) do not split sentences, and the
// utterance is emitted ~1.2 s after speech actually ends. Shorter
// hangovers chop phrases into fragments the models cannot transcribe.
const HANGOVER_SECS: f64 = 1.2;
const PRE_FRAMES: usize = 16; // 480 ms lookback so onsets are not clipped
const MIN_UTTERANCE_SECS: f64 = 0.35;
const MAX_UTTERANCE_SECS: f64 = 20.0;

/// Path to the Silero VAD ONNX model (v6.2, 16 kHz build).
/// Override with `NEVERLAND_SILERO_VAD`; `NEVERLAND_VAD=energy`
/// disables Silero entirely.
pub fn silero_model_path() -> PathBuf {
    if let Some(p) = crate::store::env_or_legacy("OPENDIALOGUE_SILERO_VAD", "NEVERLAND_SILERO_VAD") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    crate::store::data_dir().join("models/silero_vad.onnx")
}

/// Streaming Silero VAD (v6.2 ONNX): 512-sample frames with 64 samples
/// of left context and an LSTM state carried between frames, exactly
/// as upstream's OnnxWrapper feeds it. Returns speech probability.
struct SileroVad {
    session: parakeet_rs::ort::session::Session,
    state: Vec<f32>, // [2, 1, 128]
    context: [f32; 64],
}

impl SileroVad {
    fn load(path: &Path) -> Option<Self> {
        let env = crate::transcribe::ort_env().ok()?;
        let session = parakeet_rs::ort::session::Session::builder(&env)
            .ok()?
            .commit_from_file(path)
            .ok()?;
        Some(Self {
            session,
            state: vec![0.0; 256],
            context: [0.0; 64],
        })
    }

    fn prob(&mut self, frame: &[f32]) -> Option<f32> {
        if frame.len() != FRAME {
            return None;
        }
        let mut input = [0.0f32; 576];
        input[..64].copy_from_slice(&self.context);
        input[64..].copy_from_slice(frame);
        let input_t =
            parakeet_rs::ort::value::TensorRef::<f32>::from_array_view(([1usize, 576], &input[..]))
                .ok()?;
        let state_t = parakeet_rs::ort::value::TensorRef::<f32>::from_array_view((
            [2usize, 1, 128],
            &self.state[..],
        ))
        .ok()?;
        let sr_t =
            parakeet_rs::ort::value::TensorRef::<i64>::from_array_view((Vec::<usize>::new(), &[16000i64][..]))
                .ok()?;
        let outputs = self
            .session
            .run(parakeet_rs::ort::inputs!["input" => input_t, "state" => state_t, "sr" => sr_t])
            .ok()?;
        let prob = outputs["output"]
            .try_extract_array::<f32>()
            .ok()?
            .iter()
            .next()
            .copied()?;
        if let Ok(st) = outputs["stateN"].try_extract_array::<f32>() {
            let v: Vec<f32> = st.iter().copied().collect();
            if v.len() == 256 {
                self.state = v;
            }
        }
        self.context.copy_from_slice(&frame[FRAME - 64..]);
        Some(prob)
    }
}

pub struct Vad {
    speaker: &'static str,
    buf: Vec<f32>,
    pre: Vec<f32>,
    speech_start: Option<f64>,
    last_speech: f64,
    stream_t: f64,
    noise_rms: f32,
    noise_init: bool,
    onset_run: usize,
    onset_frames: usize,
    /// Speech probability of the most recent frame (Silero, or
    /// energy-derived 0/1) — read by the reader for stream events.
    last_prob: f32,
    silero: Option<SileroVad>,
    silero_error_logged: bool,
}

impl Vad {
    /// Auto VAD: Silero when its model is present (fallback: energy).
    pub fn new(speaker: &'static str) -> Self {
        Self::with_backend(speaker, true)
    }

    /// Energy VAD only (used by synthetic-tone unit tests).
    pub fn new_energy(speaker: &'static str) -> Self {
        Self::with_backend(speaker, false)
    }

    fn with_backend(speaker: &'static str, use_silero: bool) -> Self {
        let mut silero: Option<SileroVad> = None;
        if use_silero && crate::store::env_or_legacy("OPENDIALOGUE_VAD", "NEVERLAND_VAD").map(|v| v != "energy").unwrap_or(true) {
            let path = silero_model_path();
            if path.exists() {
                match SileroVad::load(&path) {
                    Some(s) => {
                        eprintln!("[vad] silero loaded for {speaker}");
                        silero = Some(s);
                    }
                    None => {
                        eprintln!("[vad] silero load failed for {speaker}; energy VAD fallback");
                    }
                }
            } else {
                eprintln!("[vad] silero model missing at {}; energy VAD fallback", path.display());
            }
        }
        // Silero probabilities are smooth enough to confirm onset in
        // 2 frames (64 ms, like T3's 60 ms); energy needs 3.
        let onset_frames = if silero.is_some() { 2 } else { ONSET_FRAMES };
        Self {
            speaker,
            buf: Vec::new(),
            pre: Vec::new(),
            speech_start: None,
            last_speech: 0.0,
            stream_t: 0.0,
            noise_rms: 0.0,
            noise_init: false,
            onset_run: 0,
            onset_frames,
            last_prob: 0.0,
            silero,
            silero_error_logged: false,
        }
    }

    fn onset_threshold(&self) -> f32 {
        (self.noise_rms * NOISE_MULT).clamp(MIN_ONSET_RMS, MAX_ONSET_RMS)
    }

    fn continue_threshold(&self) -> f32 {
        (self.onset_threshold() * CONTINUE_FACTOR).max(MIN_CONTINUE_RMS)
    }

    fn update_noise(&mut self, rms: f32) {
        if !self.noise_init {
            self.noise_rms = rms;
            self.noise_init = true;
            return;
        }
        let alpha = if rms < self.noise_rms {
            NOISE_ALPHA_DOWN
        } else {
            NOISE_ALPHA_UP
        };
        self.noise_rms += alpha * (rms - self.noise_rms);
    }

    fn push_pre(&mut self, frame: &[f32]) {
        self.pre.extend_from_slice(frame);
        let max_pre = PRE_FRAMES * FRAME;
        if self.pre.len() > max_pre {
            let drop_n = self.pre.len() - max_pre;
            self.pre.drain(..drop_n);
        }
    }

    fn flush(&mut self) -> Option<Utterance> {
        self.onset_run = 0;
        let mut start = self.speech_start.take()?;
        let mut samples = std::mem::take(&mut self.buf);
        // Trim leading/trailing silence before Whisper sees the audio.
        // Leftover lookback+hangover silence is the classic trigger for
        // hallucinated closings ("Thank you", "Bye") on short utterances.
        let n_frames = samples.len() / FRAME;
        if n_frames >= 4 {
            let frame_rms = |s: &[f32]| {
                (s.iter().map(|x| x * x).sum::<f32>() / s.len().max(1) as f32).sqrt()
            };
            let thresh = self.continue_threshold().max(0.004);
            let mut first = 0usize;
            while first < n_frames
                && frame_rms(&samples[first * FRAME..(first + 1) * FRAME]) < thresh
            {
                first += 1;
            }
            let mut last = n_frames;
            while last > first
                && frame_rms(&samples[(last - 1) * FRAME..last * FRAME]) < thresh
            {
                last -= 1;
            }
            if last <= first {
                return None;
            }
            let keep_from = first.saturating_sub(8); // 240 ms pad: fricative onsets (f, s, th) are quiet
            let keep_to = (last + 7).min(n_frames); // ~210 ms pad
            let cut = keep_from * FRAME;
            if cut > 0 {
                samples.drain(..cut);
                start += cut as f64 / 16000.0;
            }
            let keep_len = ((keep_to - keep_from) * FRAME).min(samples.len());
            samples.truncate(keep_len);
        }
        if samples.len() < (MIN_UTTERANCE_SECS * 16000.0) as usize {
            return None;
        }
        Some(Utterance {
            speaker: self.speaker,
            start_secs: start,
            samples,
        })
    }

    /// Feed one 32 ms frame; returns a finished utterance when speech ends.
    pub fn push_frame(&mut self, frame: &[f32]) -> Option<Utterance> {
        if frame.is_empty() {
            return None;
        }
        let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
        // Speech likelihood: Silero probability when available, else
        // the adaptive energy thresholds (unchanged fallback path).
        let silero_prob = self.silero.as_mut().and_then(|s| s.prob(frame));
        if silero_prob.is_none()
            && frame.len() == FRAME
            && self.silero.is_some()
            && !self.silero_error_logged
        {
            eprintln!("[vad] silero inference failed; energy fallback for this frame");
            self.silero_error_logged = true;
        }
        let (onset_like, continue_like) = match silero_prob {
            Some(p) => (p >= 0.5, p >= 0.35),
            None => (
                rms >= self.onset_threshold(),
                rms >= self.continue_threshold(),
            ),
        };
        self.last_prob = silero_prob.unwrap_or(if continue_like { 1.0 } else { 0.0 });
        let mut done = None;
        if self.speech_start.is_some() {
            self.buf.extend_from_slice(frame);
            if continue_like {
                self.last_speech = self.stream_t;
            } else if self.stream_t - self.last_speech > HANGOVER_SECS {
                done = self.flush();
            }
        } else if onset_like {
            self.onset_run += 1;
            self.push_pre(frame);
            if self.onset_run >= self.onset_frames {
                self.buf = std::mem::take(&mut self.pre);
                // `pre` includes the current frame, whose start is
                // stream_t; backdate to the earliest buffered frame.
                let back = (self.buf.len() - frame.len()) as f64 / 16000.0;
                self.speech_start = Some((self.stream_t - back).max(0.0));
                self.last_speech = self.stream_t;
                self.onset_run = 0;
            }
        } else {
            self.onset_run = 0;
            if silero_prob.is_none() {
                self.update_noise(rms);
            }
            self.push_pre(frame);
        }
        if self.speech_start.is_some()
            && self.buf.len() > (MAX_UTTERANCE_SECS * 16000.0) as usize
        {
            done = self.flush();
        }
        self.stream_t += FRAME as f64 / 16000.0;
        done
    }

    pub fn finish(&mut self) -> Option<Utterance> {
        self.flush()
    }
}

#[cfg(not(target_os = "windows"))]
pub struct LiveCapture {
    children: Vec<Child>,
    handles: Vec<std::thread::JoinHandle<()>>,
    started: Instant,
    pub mic_level: std::sync::Arc<std::sync::Mutex<f32>>,
    pub sys_level: std::sync::Arc<std::sync::Mutex<f32>>,
}

#[cfg(target_os = "windows")]
pub struct LiveCapture {
    streams: Vec<cpal::Stream>,
    handles: Vec<std::thread::JoinHandle<()>>,
    paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
    started: Instant,
    pub mic_level: std::sync::Arc<std::sync::Mutex<f32>>,
    pub sys_level: std::sync::Arc<std::sync::Mutex<f32>>,
}

/// One raw VAD frame streamed to the transcription worker in
/// streaming mode, with its speech probability and stream time.
pub struct FrameEvent {
    pub speaker: &'static str,
    pub samples: Vec<f32>,
    pub prob: f32,
    pub stream_t: f64,
}

fn spawn_reader(
    stdout: std::process::ChildStdout,
    speaker: &'static str,
    level: std::sync::Arc<std::sync::Mutex<f32>>,
    tx: std::sync::mpsc::SyncSender<Utterance>,
    frame_tx: Option<std::sync::mpsc::SyncSender<FrameEvent>>,
) -> std::thread::JoinHandle<()> {
    let streaming = frame_tx.is_some();
    std::thread::spawn(move || {
        use std::io::Read;
        let mut reader = std::io::BufReader::new(stdout);
        let mut vad = Vad::new(speaker);
        let mut bytes = vec![0u8; FRAME * 2];
        let mut filled = 0usize;
        loop {
            match reader.read(&mut bytes[filled..]) {
                Ok(0) => break,
                Ok(n) => {
                    filled += n;
                    if filled < bytes.len() { continue; }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
            let mut frame = Vec::with_capacity(FRAME);
            for i in 0..FRAME {
                let v = i16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                frame.push(v as f32 / 32768.0);
            }
            let rms =
                (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
            if let Ok(mut l) = level.lock() {
                *l = rms.max(*l * 0.85);
            }
            let utt = vad.push_frame(&frame);
            if let Some(ftx) = &frame_tx {
                let _ = ftx.send(FrameEvent {
                    speaker,
                    samples: frame.clone(),
                    prob: vad.last_prob,
                    stream_t: vad.stream_t - FRAME as f64 / 16000.0,
                });
            }
            if !streaming {
                if let Some(u) = utt {
                    let _ = tx.send(u);
                }
            }
            filled = 0;
        }
        // Preserve complete 16-bit samples from the final partial 30 ms frame.
        let sample_bytes = filled & !1;
        if sample_bytes >= 2 {
            let frame: Vec<f32> = bytes[..sample_bytes]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                .collect();
            let utt = vad.push_frame(&frame);
            if let Some(ftx) = &frame_tx {
                let _ = ftx.send(FrameEvent {
                    speaker,
                    samples: frame.clone(),
                    prob: vad.last_prob,
                    stream_t: vad.stream_t - FRAME as f64 / 16000.0,
                });
            }
            if !streaming {
                if let Some(u) = utt { let _ = tx.send(u); }
            }
        }
        if !streaming {
            if let Some(u) = vad.finish() {
                let _ = tx.send(u);
            }
        }
    })
}

fn spawn_pw_cat(
    extra: &[&str],
    speaker: &'static str,
    level: std::sync::Arc<std::sync::Mutex<f32>>,
    tx: std::sync::mpsc::SyncSender<Utterance>,
    frame_tx: Option<std::sync::mpsc::SyncSender<FrameEvent>>,
) -> std::io::Result<(Child, std::thread::JoinHandle<()>)> {
    let mut child = Command::new("pw-cat")
        .args(["--record", "--raw", "--rate", "16000", "--channels", "1", "--format", "s16"])
        .args(extra)
        .arg("-")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let stdout = child.stdout.take().expect("piped stdout");
    let handle = spawn_reader(stdout, speaker, level, tx, frame_tx);
    Ok((child, handle))
}

#[cfg(not(target_os = "windows"))]
impl LiveCapture {
    /// Start live capture. `mic_target` is a `pw-cat --target` value
    /// (source serial or node name); `None` captures the default source.
    /// `sys_target` likewise selects the system-audio sink/monitor;
    /// `None` captures the default sink's monitor feed.
    /// With `stream_frames`, readers also forward every VAD frame to
    /// the worker for streaming recognition (and stop sending
    /// utterances); the returned frame receiver is then `Some`.
    pub fn start(
        mic_target: Option<&str>,
        sys_target: Option<&str>,
        stream_frames: bool,
    ) -> std::io::Result<(Self, std::sync::mpsc::Receiver<Utterance>, Option<std::sync::mpsc::Receiver<FrameEvent>>)> {
        // Bounded queues: if recognition lags, backpressure stops
        // at the reader instead of buffering audio without limit.
        // 16 utterances is minutes of audio; 512 frames is ~16 s.
        let (tx, rx) = std::sync::mpsc::sync_channel(16);
        let (frame_tx, frame_rx) = if stream_frames {
            let (t, r) = std::sync::mpsc::sync_channel(512);
            (Some(t), Some(r))
        } else {
            (None, None)
        };
        let mic_level = std::sync::Arc::new(std::sync::Mutex::new(0.0));
        let sys_level = std::sync::Arc::new(std::sync::Mutex::new(0.0));

        let mut mic_args: Vec<String> = Vec::new();
        if let Some(target) = mic_target.filter(|t| !t.is_empty()) {
            mic_args.push("--target".to_string());
            mic_args.push(target.to_string());
        }
        let mic_refs: Vec<&str> = mic_args.iter().map(String::as_str).collect();
        let (mic_child, mic_thread) = spawn_pw_cat(
            &mic_refs,
            "You",
            mic_level.clone(),
            tx.clone(),
            frame_tx.clone(),
        )?;
        let mut sys_args: Vec<String> = Vec::new();
        let sys_target = sys_target
            .filter(|t| !t.is_empty())
            .map(|t| t.to_string())
            .or_else(default_sink_target);
        if let Some(target) = sys_target {
            sys_args.push("--target".to_string());
            sys_args.push(target);
        }
        let sys_refs: Vec<&str> = sys_args.iter().map(String::as_str).collect();
        let (sys_child, sys_thread) = match spawn_pw_cat(&sys_refs, "Others", sys_level.clone(), tx, frame_tx) {
            Ok(v) => v,
            Err(e) => {
                sigint(&mic_child);
                return Err(e);
            }
        };
        Ok((
            Self {
                children: vec![mic_child, sys_child],
                handles: vec![mic_thread, sys_thread],
                started: Instant::now(),
                mic_level,
                sys_level,
            },
            rx,
            frame_rx,
        ))
    }


    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn level(&self, mic: bool) -> f32 {
        let arc = if mic { &self.mic_level } else { &self.sys_level };
        arc.lock().map(|l| *l).unwrap_or(0.0)
    }

    /// Freeze both capture processes. Reader threads block, VAD clock
    /// stops with the audio, so resume continues the same timeline.
    pub fn pause(&self) {
        for c in &self.children {
            sig(c, "-STOP");
        }
    }

    pub fn resume(&self) {
        for c in &self.children {
            sig(c, "-CONT");
        }
    }

    /// Stop capture, flush final utterances into the channel, reap threads.
    pub fn stop(mut self) -> u64 {
        // A paused (SIGSTOP'd) pw-cat cannot act on SIGINT until continued;
        // without CONT the reader-thread join below hangs forever.
        for c in &self.children {
            sig(c, "-CONT");
        }
        for c in &self.children {
            sigint(c);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        for mut c in self.children.drain(..) {
            let _ = c.wait();
        }
        self.started.elapsed().as_secs()
    }
}

#[cfg(target_os = "windows")]
impl LiveCapture {
    pub fn start(
        mic_target: Option<&str>,
        sys_target: Option<&str>,
        stream_frames: bool,
    ) -> std::io::Result<(Self, std::sync::mpsc::Receiver<Utterance>, Option<std::sync::mpsc::Receiver<FrameEvent>>)> {
        use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
        use std::sync::atomic::{AtomicBool, Ordering};

        let (tx, rx) = std::sync::mpsc::sync_channel(16);
        let (frame_tx, frame_rx) = if stream_frames {
            let (t, r) = std::sync::mpsc::sync_channel(512);
            (Some(t), Some(r))
        } else {
            (None, None)
        };
        let mic_level = std::sync::Arc::new(std::sync::Mutex::new(0.0));
        let sys_level = std::sync::Arc::new(std::sync::Mutex::new(0.0));
        let paused = std::sync::Arc::new(AtomicBool::new(false));
        let stop_flag = std::sync::Arc::new(AtomicBool::new(false));

        let host = cpal::default_host();
        let mic_dev = mic_target
            .filter(|t| !t.is_empty())
            .and_then(|name| {
                host.input_devices()
                    .ok()?
                    .find(|d| d.name().ok().as_deref() == Some(name))
            })
            .or_else(|| host.default_input_device())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "No microphone found"))?;

        let sys_dev = sys_target
            .filter(|t| !t.is_empty())
            .and_then(|name| {
                host.output_devices()
                    .ok()?
                    .find(|d| d.name().ok().as_deref() == Some(name))
            })
            .or_else(|| host.default_output_device())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "No output device found"))?;

        let mic_cfg = mic_dev
            .default_input_config()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        let sys_cfg = sys_dev
            .default_output_config()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

        let (mic_stream, mic_handle) = spawn_cpal_capture(
            &mic_dev,
            mic_cfg,
            "You",
            mic_level.clone(),
            tx.clone(),
            frame_tx.clone(),
            paused.clone(),
            stop_flag.clone(),
        )?;
        let (sys_stream, sys_handle) = spawn_cpal_capture(
            &sys_dev,
            sys_cfg,
            "Others",
            sys_level.clone(),
            tx,
            frame_tx,
            paused.clone(),
            stop_flag.clone(),
        )?;
        mic_stream
            .play()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        sys_stream
            .play()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

        Ok((
            Self {
                streams: vec![mic_stream, sys_stream],
                handles: vec![mic_handle, sys_handle],
                paused,
                stop_flag,
                started: Instant::now(),
                mic_level,
                sys_level,
            },
            rx,
            frame_rx,
        ))
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn level(&self, mic: bool) -> f32 {
        let arc = if mic { &self.mic_level } else { &self.sys_level };
        arc.lock().map(|l| *l).unwrap_or(0.0)
    }

    pub fn pause(&self) {
        self.paused.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn resume(&self) {
        self.paused.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn stop(mut self) -> u64 {
        self.paused.store(false, std::sync::atomic::Ordering::Relaxed);
        self.stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        self.streams.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        self.started.elapsed().as_secs()
    }
}

#[cfg(target_os = "windows")]
fn spawn_cpal_capture(
    device: &cpal::Device,
    supported_cfg: cpal::SupportedStreamConfig,
    speaker: &'static str,
    level: std::sync::Arc<std::sync::Mutex<f32>>,
    tx: std::sync::mpsc::SyncSender<Utterance>,
    frame_tx: Option<std::sync::mpsc::SyncSender<FrameEvent>>,
    paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::io::Result<(cpal::Stream, std::thread::JoinHandle<()>)> {
    use cpal::traits::DeviceTrait;
    use std::sync::atomic::Ordering;

    let sample_format = supported_cfg.sample_format();
    let cfg: cpal::StreamConfig = supported_cfg.into();
    let channels = cfg.channels.max(1) as usize;
    let in_rate = cfg.sample_rate.0.max(1) as f64;
    let (pcm_tx, pcm_rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(128);

    let err_fn = |_err| {};
    let paused_cb = paused.clone();
    let push_mono = move |mono: Vec<f32>| {
        if !paused_cb.load(Ordering::Relaxed) && !mono.is_empty() {
            let _ = pcm_tx.try_send(mono);
        }
    };

    let stream = match sample_format {
        cpal::SampleFormat::F32 => {
            let push = push_mono.clone();
            device.build_input_stream(
                &cfg,
                move |data: &[f32], _| {
                    let mono: Vec<f32> = data
                        .chunks(channels)
                        .map(|ch| ch.iter().copied().sum::<f32>() / ch.len() as f32)
                        .collect();
                    push(mono);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::I16 => {
            let push = push_mono.clone();
            device.build_input_stream(
                &cfg,
                move |data: &[i16], _| {
                    let mono: Vec<f32> = data
                        .chunks(channels)
                        .map(|ch| {
                            ch.iter().map(|&s| s as f32 / 32768.0).sum::<f32>() / ch.len() as f32
                        })
                        .collect();
                    push(mono);
                },
                err_fn,
                None,
            )
        }
        cpal::SampleFormat::U16 => device.build_input_stream(
            &cfg,
            move |data: &[u16], _| {
                let mono: Vec<f32> = data
                    .chunks(channels)
                    .map(|ch| {
                        ch.iter()
                            .map(|&s| (s as f32 - 32768.0) / 32768.0)
                            .sum::<f32>()
                            / ch.len() as f32
                    })
                    .collect();
                push_mono(mono);
            },
            err_fn,
            None,
        ),
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                format!("Unsupported sample format: {other:?}"),
            ));
        }
    }
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;

    let streaming = frame_tx.is_some();
    let handle = std::thread::spawn(move || {
        let mut vad = Vad::new(speaker);
        let mut resampled: Vec<f32> = Vec::with_capacity(FRAME * 2);
        let step = in_rate / 16000.0;
        let mut frac_pos = 0.0f64;
        let mut prev_sample = 0.0f32;
        let mut has_prev = false;

        while !stop_flag.load(Ordering::Relaxed) {
            let chunk = match pcm_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(c) => c,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            };
            if (in_rate - 16000.0).abs() < 1.0 {
                resampled.extend_from_slice(&chunk);
            } else {
                for &s in &chunk {
                    if !has_prev {
                        prev_sample = s;
                        has_prev = true;
                        continue;
                    }
                    while frac_pos < 1.0 {
                        let v = prev_sample + (s - prev_sample) * frac_pos as f32;
                        resampled.push(v);
                        frac_pos += step;
                    }
                    frac_pos -= 1.0;
                    prev_sample = s;
                }
            }
            while resampled.len() >= FRAME {
                let frame: Vec<f32> = resampled.drain(..FRAME).collect();
                let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
                if let Ok(mut l) = level.lock() {
                    *l = rms.max(*l * 0.85);
                }
                let utt = vad.push_frame(&frame);
                if let Some(ftx) = &frame_tx {
                    let _ = ftx.send(FrameEvent {
                        speaker,
                        samples: frame,
                        prob: vad.last_prob,
                        stream_t: vad.stream_t - FRAME as f64 / 16000.0,
                    });
                }
                if !streaming {
                    if let Some(u) = utt {
                        let _ = tx.send(u);
                    }
                }
            }
        }
        if !streaming {
            if let Some(u) = vad.finish() {
                let _ = tx.send(u);
            }
        }
    });

    Ok((stream, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_two_seconds_from_real_devices() {
        if Command::new("pw-record")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_err()
        {
            return; // no PipeWire on this machine
        }
        let dir = std::env::temp_dir().join("opendialogue-test-rec");
        let _ = std::fs::remove_dir_all(&dir);
        let rec = Recorder::start(&dir).expect("recorders start");
        std::thread::sleep(Duration::from_secs(2));
        let secs = rec.stop();
        assert!(secs >= 1, "duration recorded: {secs}");
        for name in ["microphone.wav", "system.wav"] {
            let meta = std::fs::metadata(dir.join(name)).expect(name);
            assert!(meta.len() > 10_000, "{name} too small: {}", meta.len());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sink_target_prefers_serial_then_name() {
        let sample = "id 75, type PipeWire:Interface:Node\n  * node.name = \"alsa_output.usb-Generic_Xiaomi\"\n  * object.serial = \"2888\"\n";
        assert_eq!(parse_sink_target(sample).as_deref(), Some("2888"));
        let name_only = "id 75, type PipeWire:Interface:Node\n    node.name = \"alsa_output.foo\"\n";
        assert_eq!(
            parse_sink_target(name_only).as_deref(),
            Some("alsa_output.foo")
        );
        assert_eq!(parse_sink_target("no target here"), None);
    }

    #[test]
    fn mic_sources_parse_filters_and_dedupes() {
        let dump = r#"[
          {"id":54,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":60,"node.name":"alsa_input.pci-0000","node.description":"Built-in Audio Analog Stereo","node.nick":"ALC257 Analog"}}},
          {"id":55,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":61,"node.name":"alsa_output.pci-0000.monitor","node.description":"Monitor of Built-in Audio"}}},
          {"id":53,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","object.serial":59,"node.name":"alsa_output.pci-0000"}}},
          {"id":56,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":60,"node.name":"duplicate"}}},
          {"id":57,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","node.name":"no-serial-source"}}}
        ]"#;
        let got = parse_mic_sources(dump);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].serial, "60");
        assert_eq!(got[0].name, "alsa_input.pci-0000");
        assert_eq!(got[0].description, "Built-in Audio Analog Stereo");
        assert!(parse_mic_sources("not json").is_empty());
    }

    #[test]
    fn system_sources_parse_sinks_and_monitors() {
        let dump = r#"[
          {"id":53,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","object.serial":59,"node.name":"alsa_output.pci-0000","node.description":"Built-in Audio Analog Stereo"}}},
          {"id":88,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":90,"node.name":"alsa_output.pci-0000.monitor","node.description":"Monitor of Built-in Audio"}}},
          {"id":79,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","object.serial":12452,"node.name":"alsa_output.usb-earphones","node.description":"USB Earphones"}}},
          {"id":54,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":60,"node.name":"alsa_input.pci-0000"}}},
          {"id":89,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Source","object.serial":91,"node.name":"alsa_output.usb-other.monitor","node.description":"Monitor of USB Other"}}},
          {"id":90,"type":"PipeWire:Interface:Node","info":{"props":{"media.class":"Audio/Sink","object.serial":59,"node.name":"duplicate-serial-sink"}}}
        ]"#;
        let got = parse_system_sources(dump);
        // Sink 59, its monitor (90) skipped as a dup of the sink, sink
        // 12452, the mic source excluded, a lone monitor kept.
        assert_eq!(got.len(), 3, "{got:?}");
        assert_eq!(got[0].serial, "59");
        assert!(!got[0].is_monitor);
        assert_eq!(got[1].serial, "12452");
        assert_eq!(got[2].serial, "91");
        assert!(got[2].is_monitor);
        assert!(parse_system_sources("not json").is_empty());
    }

    #[test]
    fn vad_emits_one_utterance_for_a_burst() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let tone: Vec<f32> = (0..FRAME)
            .map(|i| 0.5 * ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()))
            .collect();
        let mut emitted = Vec::new();
        for _ in 0..33 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
            }
        }
        for _ in 0..66 {
            if let Some(u) = vad.push_frame(&tone) {
                emitted.push(u);
            }
        }
        for _ in 0..50 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
            }
        }
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert_eq!(emitted.len(), 1, "expected exactly one utterance");
        let u = &emitted[0];
        assert_eq!(u.speaker, "You");
        // Bound widened from >0.6: the lookback grew 300 ms -> 480 ms,
        // so the utterance legitimately starts earlier (onset kept).
        assert!(u.start_secs > 0.45 && u.start_secs < 1.0, "start {}", u.start_secs);
        assert!(u.samples.len() > 16000, "samples {}", u.samples.len());
    }

    fn tone_frame(amp: f32) -> Vec<f32> {
        (0..FRAME)
            .map(|i| amp * ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()))
            .collect()
    }

    fn feed(vad: &mut Vad, frame: &[f32], n: usize, out: &mut Vec<Utterance>) {
        for _ in 0..n {
            if let Some(u) = vad.push_frame(frame) {
                out.push(u);
            }
        }
    }

    #[test]
    fn vad_detects_quiet_speech_above_adaptive_floor() {
        // Background RMS ~0.003, quiet speech RMS ~0.011: inaudible to
        // the old fixed 0.02 threshold, clear of the adaptive one
        // (2.8 * 0.003 = 0.0084).
        let mut vad = Vad::new_energy("You");
        let noise = tone_frame(0.0042);
        let quiet = tone_frame(0.016);
        let mut emitted = Vec::new();
        feed(&mut vad, &noise, 100, &mut emitted); // 3 s to learn the floor
        feed(&mut vad, &quiet, 66, &mut emitted);
        feed(&mut vad, &noise, 50, &mut emitted);
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert_eq!(emitted.len(), 1, "quiet speech in noise not detected");
    }

    #[test]
    fn vad_onset_timing_and_close_latency() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let tone = tone_frame(0.5);
        let mut emitted = Vec::new();
        feed(&mut vad, &silence, 33, &mut emitted);
        let tone_start = 33.0 * FRAME as f64 / 16000.0; // 0.99 s
        feed(&mut vad, &tone, 66, &mut emitted);
        // Utterance must close ~HANGOVER_SECS (1.2 s) after speech ends,
        // without finish(). The longer hangover keeps phrases whole.
        let mut tail_frames = 0usize;
        while emitted.is_empty() && tail_frames < 100 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
                break;
            }
            tail_frames += 1;
        }
        assert_eq!(emitted.len(), 1, "no utterance emitted on hangover");
        let u = &emitted[0];
        assert!(
            u.start_secs >= tone_start - 0.55 && u.start_secs <= tone_start + 0.05,
            "onset {} vs tone at {}",
            u.start_secs,
            tone_start
        );
        let close_delay = tail_frames as f64 * FRAME as f64 / 16000.0;
        assert!(
            (1.05..=1.45).contains(&close_delay),
            "close delay {close_delay:.2}s"
        );
    }

    #[test]
    fn vad_does_not_split_across_half_second_pause() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let tone = tone_frame(0.5);
        let mut emitted = Vec::new();
        feed(&mut vad, &tone, 33, &mut emitted); // 1 s
        feed(&mut vad, &silence, 17, &mut emitted); // 0.51 s breath/pause
        feed(&mut vad, &tone, 33, &mut emitted); // 1 s
        feed(&mut vad, &silence, 50, &mut emitted);
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert_eq!(emitted.len(), 1, "0.5 s pause split the sentence");
    }

    #[test]
    fn vad_trims_trailing_hangover_silence() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let tone: Vec<f32> = (0..FRAME)
            .map(|i| 0.5 * ((2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()))
            .collect();
        let mut emitted = Vec::new();
        for _ in 0..33 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
            }
        }
        for _ in 0..66 {
            if let Some(u) = vad.push_frame(&tone) {
                emitted.push(u);
            }
        }
        for _ in 0..60 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
            }
        }
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert_eq!(emitted.len(), 1);
        let n = emitted[0].samples.len();
        // Untrimmed would be ~55k (lookback + tone + hangover); trimmed keeps
        // the tone plus small pads only.
        assert!(n > 66 * FRAME, "tone missing: {n}");
        assert!(n < 42_000, "trailing silence not trimmed: {n}");
    }

    #[test]
    fn vad_silence_only_yields_nothing() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let noise = tone_frame(0.0042); // steady room noise, RMS ~0.003
        let mut emitted = Vec::new();
        feed(&mut vad, &silence, 100, &mut emitted);
        feed(&mut vad, &noise, 100, &mut emitted);
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert!(emitted.is_empty(), "silence/noise produced an utterance");
    }

    #[test]
    fn vad_rejects_single_click_transient() {
        let mut vad = Vad::new_energy("You");
        let silence = vec![0.0f32; FRAME];
        let click = tone_frame(0.9);
        let mut emitted = Vec::new();
        feed(&mut vad, &silence, 33, &mut emitted);
        feed(&mut vad, &click, 1, &mut emitted);
        feed(&mut vad, &silence, 50, &mut emitted);
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert!(emitted.is_empty(), "single-frame click became speech");
    }

    #[test]
    fn silero_vad_detects_real_speech_and_rejects_silence() {
        if !silero_model_path().exists() {
            eprintln!("skipping: silero model not downloaded");
            return;
        }
        let sample = crate::store::data_dir().join("test-data/jfk.wav");
        if !sample.exists() {
            eprintln!("skipping: JFK sample not downloaded");
            return;
        }
        let samples = crate::transcribe::read_wav_16k_mono(&sample).expect("read sample");
        let silence = vec![0.0f32; FRAME];
        // Real speech through the auto (Silero) backend.
        let mut vad = Vad::new("You");
        assert!(vad.silero.is_some(), "silero backend should be active");
        let mut emitted = Vec::new();
        for chunk in samples.chunks(FRAME) {
            if chunk.len() == FRAME {
                if let Some(u) = vad.push_frame(chunk) {
                    emitted.push(u);
                }
            }
        }
        for _ in 0..70 {
            if let Some(u) = vad.push_frame(&silence) {
                emitted.push(u);
            }
        }
        if let Some(u) = vad.finish() {
            emitted.push(u);
        }
        assert!(!emitted.is_empty(), "silero missed real speech");
        let total: usize = emitted.iter().map(|u| u.samples.len()).sum();
        assert!(total > 16_000 * 3, "too little speech captured: {total}");
        // Pure silence must never become speech (the hallucination source).
        let mut vad2 = Vad::new("You");
        let mut emitted2 = Vec::new();
        for _ in 0..94 {
            if let Some(u) = vad2.push_frame(&silence) {
                emitted2.push(u);
            }
        }
        if let Some(u) = vad2.finish() {
            emitted2.push(u);
        }
        assert!(emitted2.is_empty(), "silero fired on pure silence");
    }
}
