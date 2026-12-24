mod assets;
mod audio;
mod store;
mod transcribe;
mod updater;

use crate::assets::{avatar_image, hero_bg_image, huge_icon};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::{Scrollbar, ScrollbarMode};

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Same-speaker fragments buffered for merged transcription. Models fail
/// on isolated 1-2 word pieces; a chunk of connected phrases gives them
/// sentence context (the previous context-filter approach dropped whole
/// sentences when the model merged context and new speech into one
/// segment, so chunks are now formed before transcription instead).
struct PendingChunk {
    samples: Vec<f32>,
    first_start: f64,
    last_end: f64,
    last_arrival: Instant,
}

/// One merged chunk handed to the transcription worker thread.
struct TranscribeJob {
    speaker: &'static str,
    samples: Vec<f32>,
    first_start: f64,
    meeting_id: Option<i64>,
    resume_offset_secs: f64,
}

/// Worker result: display rows (already echo-deduped and saved),
/// plus DB row ids the UI must retract (echo copies replaced by an
/// authoritative channel segment that arrived later).
struct TranscribeResult {
    rows: Vec<ShownSeg>,
    remove_ids: Vec<i64>,
}

/// One recently emitted segment, kept by the worker for bidirectional
/// echo dedupe between the mic ("You") and system channels.
struct RecentSeg {
    norm: String,
    abs_start: f64,
    abs_end: f64,
    is_you: bool,
    db_id: Option<i64>,
}

/// True when two segment intervals overlap or nearly touch (within
/// `gap` seconds). Start-time distance alone fails when one channel
/// merges a long multi-sentence segment starting seconds earlier.
fn intervals_near(a_start: f64, a_end: f64, b_start: f64, b_end: f64, gap: f64) -> bool {
    a_start <= b_end + gap && b_start <= a_end + gap
}

/// Transcription worker: owns both engines, the diarizer, and the
/// echo-dedupe history for one meeting. Runs jobs FIFO; exits when
/// the job channel closes (Stop drops the sender after draining).
fn worker_loop(
    job_rx: std::sync::mpsc::Receiver<TranscribeJob>,
    result_tx: std::sync::mpsc::Sender<TranscribeResult>,
) {
    let engine = match transcribe::Engine::load_default() {
        Ok(e) => Some(e),
        Err(e) => {
            eprintln!("[engine] load failed: {e}");
            None
        }
    };
    let mut whisper: Option<transcribe::Engine> = None;
    let diarization_on = store::env_or_legacy("OPENDIALOGUE_DIARIZATION", "NEVERLAND_DIARIZATION")
        .map(|v| v != "0")
        .unwrap_or(true);
    let diarizer = if diarization_on {
        match transcribe::Diarizer::load_default() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("[diarize] unavailable, labels stay Others: {e}");
                None
            }
        }
    } else {
        None
    };
    let mut recent: Vec<RecentSeg> = Vec::new();
    eprintln!("[engine] worker ready");
    while let Ok(job) = job_rx.recv() {
        let result = transcribe_job(&engine, &mut whisper, &diarizer, &mut recent, &job);
        if result_tx.send(result).is_err() {
            break;
        }
    }
    eprintln!("[engine] worker exiting");
}

/// Per-channel streaming state: one unified session, VAD-gated
/// segment accumulation, and the audio kept for diarizer labeling.
struct StreamChan {
    sess: parakeet_rs::ParakeetUnified,
    prefill: std::collections::VecDeque<audio::FrameEvent>,
    in_speech: bool,
    onset_run: usize,
    seg_start: f64,
    seg_end: f64,
    seg_samples: Vec<f32>,
    silence_since: Option<f64>,
    last_tentative: String,
    /// Bytes of the session transcript already committed to earlier
    /// segments. The session is never reset between segments, so the
    /// encoder/decoder keep left context (helps isolated words like
    /// counting numbers resolve in context).
    committed_bytes: usize,
}

fn stream_feed(
    chan: &mut StreamChan,
    frame: &audio::FrameEvent,
    result_tx: &std::sync::mpsc::Sender<TranscribeResult>,
    is_you: bool,
    resume_offset_secs: f64,
) {
    chan.seg_samples.extend_from_slice(&frame.samples);
    chan.seg_end = frame.stream_t + frame.samples.len() as f64 / 16000.0;
    if let Err(e) = chan.sess.transcribe_chunk(&frame.samples) {
        eprintln!("[unified] chunk failed: {e}");
        return;
    }
    let full = chan.sess.get_transcript();
    let txt = full
        .get(chan.committed_bytes..)
        .unwrap_or(&full)
        .trim()
        .to_string();
    let txt = txt.as_str();
    if !txt.is_empty() && txt != chan.last_tentative {
        chan.last_tentative = txt.to_string();
        eprintln!(
            "[stream] tentative {}: {txt:?}",
            if is_you { "You" } else { "Others" }
        );
        let _ = result_tx.send(TranscribeResult {
            rows: vec![ShownSeg {
                id: if is_you { -1 } else { -2 },
                speaker: if is_you { "You" } else { "Others" }.to_string(),
                start_secs: chan.seg_start + resume_offset_secs,
                text: txt.to_string(),
            }],
            remove_ids: Vec::new(),
        });
    }
}

fn stream_commit(
    chan: &mut StreamChan,
    recent: &mut Vec<RecentSeg>,
    diarizer: &Option<transcribe::Diarizer>,
    meeting_id: Option<i64>,
    resume_offset_secs: f64,
    is_you: bool,
    result_tx: &std::sync::mpsc::Sender<TranscribeResult>,
) {
    let tentative_id = if is_you { -1 } else { -2 };
    let _ = chan.sess.flush();
    let full = chan.sess.get_transcript();
    let text = full
        .get(chan.committed_bytes..)
        .unwrap_or(&full)
        .trim()
        .trim_start_matches(". ")
        .trim()
        .to_string();
    chan.committed_bytes = full.len();
    let start = chan.seg_start;
    let end = chan.seg_end;
    chan.in_speech = false;
    chan.onset_run = 0;
    chan.silence_since = None;
    chan.last_tentative.clear();
    let samples = std::mem::take(&mut chan.seg_samples);
    if text.is_empty() {
        let _ = result_tx.send(TranscribeResult {
            rows: Vec::new(),
            remove_ids: vec![tentative_id],
        });
        return;
    }
    eprintln!(
        "[stream] commit {} {:.1}s: {text:?}",
        if is_you { "You" } else { "Others" },
        end - start
    );
    let label = if is_you {
        "You".to_string()
    } else {
        match diarizer
            .as_ref()
            .and_then(|d| d.speaker_for(&samples))
        {
            Some(id) => format!("Speaker {}", id + 1),
            None => "Others".to_string(),
        }
    };
    let conn = match store::open() {
        Ok(c) => Some(c),
        Err(e) => {
            eprintln!("[store] cannot open meeting database: {e}");
            None
        }
    };
    let mut remove_ids: Vec<i64> = vec![tentative_id];
    let row = commit_segment(
        recent,
        &conn,
        meeting_id,
        is_you,
        &label,
        start + resume_offset_secs,
        end + resume_offset_secs,
        &text,
        &mut remove_ids,
    );
    let _ = result_tx.send(TranscribeResult {
        rows: row.into_iter().collect(),
        remove_ids,
    });
}

/// Streaming worker: per-channel unified sessions fed by VAD frames
/// as they arrive. Segments commit after 1.2 s of low-probability
/// audio (or 40 s), with tentative text emitted during speech.
/// Exits when the frame channel closes (capture stopped), after
/// committing any open segment.
fn worker_loop_streaming(
    frame_rx: std::sync::mpsc::Receiver<audio::FrameEvent>,
    result_tx: std::sync::mpsc::Sender<TranscribeResult>,
    meeting_id: Option<i64>,
    resume_offset_secs: f64,
) {
    let exec = match crate::transcribe::ort_env()
        .map(|e| parakeet_rs::ExecutionConfig::new().with_environment(e))
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[unified] env failed: {e}");
            return;
        }
    };
    let handle = match parakeet_rs::ParakeetUnifiedHandle::from_pretrained(
        transcribe::unified_path(),
        Some(exec),
    ) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("[unified] load failed: {e}");
            return;
        }
    };
    eprintln!("[unified] streaming ready");
    let diarization_on = store::env_or_legacy("OPENDIALOGUE_DIARIZATION", "NEVERLAND_DIARIZATION")
        .map(|v| v != "0")
        .unwrap_or(true);
    let diarizer = if diarization_on {
        match transcribe::Diarizer::load_default() {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("[diarize] unavailable, labels stay Others: {e}");
                None
            }
        }
    } else {
        None
    };
    let mut recent: Vec<RecentSeg> = Vec::new();
    let mut chans: std::collections::HashMap<&'static str, StreamChan> =
        std::collections::HashMap::new();
    while let Ok(frame) = frame_rx.recv() {
        let is_you = frame.speaker == "You";
        let prob = frame.prob;
        let ft = frame.stream_t;
        let chan = chans.entry(frame.speaker).or_insert_with(|| StreamChan {
            sess: parakeet_rs::ParakeetUnified::from_shared(&handle)
                .expect("unified session from shared handle"),
            prefill: std::collections::VecDeque::new(),
            in_speech: false,
            onset_run: 0,
            seg_start: 0.0,
            seg_end: 0.0,
            seg_samples: Vec::new(),
            silence_since: None,
            last_tentative: String::new(),
            committed_bytes: 0,
        });
        if !chan.in_speech {
            chan.onset_run = if prob >= 0.5 { chan.onset_run + 1 } else { 0 };
            let onset = chan.onset_run >= 2;
            chan.prefill.push_back(frame);
            if onset {
                chan.in_speech = true;
                chan.seg_start = chan
                    .prefill
                    .front()
                    .map(|f| f.stream_t)
                    .unwrap_or(ft);
                chan.silence_since = None;
                let pre: Vec<audio::FrameEvent> = chan.prefill.drain(..).collect();
                for pf in &pre {
                    stream_feed(chan, pf, &result_tx, is_you, resume_offset_secs);
                }
            } else {
                while chan.prefill.len() > 14 {
                    chan.prefill.pop_front();
                }
            }
        } else {
            if prob >= 0.35 {
                chan.silence_since = None;
            } else if chan.silence_since.is_none() {
                chan.silence_since = Some(ft);
            }
            stream_feed(chan, &frame, &result_tx, is_you, resume_offset_secs);
            let silence_long = chan
                .silence_since
                .map(|s| ft - s >= 1.2)
                .unwrap_or(false);
            let too_long = ft - chan.seg_start >= 40.0;
            if silence_long || too_long {
                stream_commit(
                    chan,
                    &mut recent,
                    &diarizer,
                    meeting_id,
                    resume_offset_secs,
                    is_you,
                    &result_tx,
                );
            }
        }
    }
    for (spk, chan) in chans.iter_mut() {
        if chan.in_speech {
            let is_you = *spk == "You";
            stream_commit(
                chan,
                &mut recent,
                &diarizer,
                meeting_id,
                resume_offset_secs,
                is_you,
                &result_tx,
            );
        }
    }
    eprintln!("[unified] streaming worker exiting");
}

/// Transcribe one job on the worker thread: engine routing (short
/// chunks prefer Whisper, loaded lazily here), diarizer label,
/// echo dedupe, DB insert. Returns display rows for the UI.
/// Every failure path logs and returns no rows — never panics.
fn transcribe_job(
    engine: &Option<transcribe::Engine>,
    whisper: &mut Option<transcribe::Engine>,
    diarizer: &Option<transcribe::Diarizer>,
    recent: &mut Vec<RecentSeg>,
    job: &TranscribeJob,
) -> TranscribeResult {
    let speaker = job.speaker;
    let samples: &[f32] = &job.samples;
    let first_start = job.first_start;
    let conn = match store::open() {
        Ok(conn) => Some(conn),
        Err(e) => {
            eprintln!("[store] cannot open meeting database: {e}");
            None
        }
    };
    // Very short chunks (single words/numbers) starve Parakeet's
    // transducer of context; Whisper's language model handles those
    // fragments better, so route short speech to it. Loading happens
    // here on the worker, so the UI never freezes for it.
    let short = samples.len() < 28_000;
    if short && whisper.is_none() && transcribe::model_path().exists() {
        match transcribe::Engine::load(&transcribe::model_path()) {
            Ok(e) => {
                eprintln!("[engine] whisper loaded for short chunks");
                *whisper = Some(e);
            }
            Err(e) => eprintln!("[engine] whisper load failed: {e}"),
        }
    }
    let (chosen, used_whisper) = if short {
        match whisper.as_ref() {
            Some(w) => (Some(w), true),
            None => (engine.as_ref(), false),
        }
    } else {
        (engine.as_ref(), false)
    };
    let empty = || TranscribeResult {
        rows: Vec::new(),
        remove_ids: Vec::new(),
    };
    let Some(chosen) = chosen else {
        eprintln!("[transcribe] no engine available for {speaker} chunk ({:.2}s)", samples.len() as f64 / 16000.0);
        return empty();
    };
    let segs = match chosen.transcribe(samples) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[transcribe] {speaker} chunk failed ({:.2}s): {e}", samples.len() as f64 / 16000.0);
            return empty();
        }
    };
    eprintln!(
        "[utter] {} {:.2}s engine={} texts={:?}",
        speaker,
        samples.len() as f64 / 16000.0,
        if used_whisper { "whisper" } else { "parakeet" },
        segs.iter().map(|s| s.text.as_str()).collect::<Vec<_>>()
    );
    // Opt-in audio retention for offline tuning (default off: audio is
    // dropped after transcription). OPENDIALOGUE_KEEP_WAV=1 keeps each
    // chunk as debug-wav/utt-N.wav in the data dir.
    static KEEP_WAV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *KEEP_WAV.get_or_init(|| store::env_or_legacy("OPENDIALOGUE_KEEP_WAV", "NEVERLAND_KEEP_WAV").is_some()) {
        static N: AtomicU64 = AtomicU64::new(0);
        let dir = store::data_dir().join("debug-wav");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join(format!(
            "utt-{}-{}.wav",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        if let Ok(mut w) = hound::WavWriter::create(&path, spec) {
            for s in samples {
                let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                let _ = w.write_sample(v);
            }
            let _ = w.finalize();
        }
    }
    let speaker_label = if speaker == "Others" {
        match diarizer
            .as_ref()
            .and_then(|d| d.speaker_for(samples))
        {
            Some(id) => format!("Speaker {}", id + 1),
            None => "Others".to_string(),
        }
    } else {
        "You".to_string()
    };
    let mut rows: Vec<ShownSeg> = Vec::new();
    let mut remove_ids: Vec<i64> = Vec::new();
    let is_you = speaker == "You";
    for seg in segs {
        let abs_start = first_start + seg.start_secs + job.resume_offset_secs;
        let abs_end = first_start + seg.end_secs + job.resume_offset_secs;
        if let Some(row) = commit_segment(
            recent,
            &conn,
            job.meeting_id,
            is_you,
            &speaker_label,
            abs_start,
            abs_end,
            &seg.text,
            &mut remove_ids,
        ) {
            rows.push(row);
        }
    }
    TranscribeResult { rows, remove_ids }
}

/// Bidirectional echo dedupe (system authoritative), DB insert, and
/// recent-segment bookkeeping for one finished segment. Shared by
/// the batch and streaming worker paths. Returns the display row
/// (`None` when dropped as crosstalk); retracted echo row ids are
/// appended to `remove_ids` for the UI to retract.
#[allow(clippy::too_many_arguments)]
fn commit_segment(
    recent: &mut Vec<RecentSeg>,
    conn: &Option<rusqlite::Connection>,
    meeting_id: Option<i64>,
    is_you: bool,
    label: &str,
    abs_start: f64,
    abs_end: f64,
    text: &str,
    remove_ids: &mut Vec<i64>,
) -> Option<ShownSeg> {
    const ECHO_GAP_SECS: f64 = 2.0;
    let norm = norm_text(text);
    recent.retain(|r| r.abs_end >= abs_start - 10.0);
    if is_you {
        let crosstalk = recent.iter().any(|r| {
            !r.is_you
                && intervals_near(abs_start, abs_end, r.abs_start, r.abs_end, ECHO_GAP_SECS)
                && is_echo(&norm, &r.norm)
        });
        if crosstalk {
            eprintln!("[dedupe] dropped You crosstalk of system line at {abs_start:.1}s: {text:?}");
            return None;
        }
    } else {
        let mut i = 0;
        while i < recent.len() {
            let matched = recent[i].is_you
                && intervals_near(abs_start, abs_end, recent[i].abs_start, recent[i].abs_end, ECHO_GAP_SECS)
                && is_echo(&recent[i].norm, &norm);
            if matched {
                let rec = recent.remove(i);
                if let (Some(conn), Some(db_id)) = (conn, rec.db_id) {
                    if let Err(e) = store::delete_segment(conn, db_id) {
                        eprintln!("[store] failed to retract echo segment {db_id}: {e}");
                    }
                }
                if let Some(db_id) = rec.db_id {
                    remove_ids.push(db_id);
                }
                eprintln!("[dedupe] system line replaces You echo at {abs_start:.1}s");
            } else {
                i += 1;
            }
        }
    }
    let mut db_id: Option<i64> = None;
    if let (Some(conn), Some(id)) = (conn, meeting_id) {
        match store::add_segment(
            conn,
            &store::Segment {
                id: 0,
                meeting_id: id,
                speaker: label.to_string(),
                start_secs: abs_start,
                end_secs: abs_end,
                text: text.to_string(),
            },
        ) {
            Ok(row_id) => db_id = Some(row_id),
            Err(e) => eprintln!("[store] failed to save transcript segment: {e}"),
        }
    }
    recent.push(RecentSeg {
        norm,
        abs_start,
        abs_end,
        is_you,
        db_id,
    });
    if recent.len() > 40 {
        recent.drain(..recent.len() - 40);
    }
    Some(ShownSeg {
        id: db_id.unwrap_or(0),
        speaker: label.to_string(),
        start_secs: abs_start,
        text: text.to_string(),
    })
}
use std::time::{Duration, Instant};

/// Set from `--autostart-meeting` (used by the watcher notification).
static AUTO_START: AtomicBool = AtomicBool::new(false);

/// Parsed launch intents from argv. Pure so the mapping from flags
/// to intents is unit-testable without a display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct IntentArgs {
    toggle_meeting: bool,
    autostart_meeting: bool,
}

fn parse_intent_args(argv: &[String]) -> IntentArgs {
    IntentArgs {
        toggle_meeting: argv.iter().any(|a| a == "--toggle-meeting"),
        autostart_meeting: argv.iter().any(|a| a == "--autostart-meeting"),
    }
}

use gpui_kit::component::*;
use gpui_kit::component::ActiveTheme;
use gpui_kit::InteractiveElement;
use gpui_kit::*;

#[derive(Debug, Clone)]
pub struct ShownSeg {
    /// DB row id (0 when not persisted, e.g. resumed display rows).
    pub id: i64,
    pub speaker: String,
    pub start_secs: f64,
    pub text: String,
}

/// Single-window navigation: library home, one transcript, settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
    Home,
    Transcript(i64),
    /// Stub filled by the settings goal.
    Settings,
}

/// Hero dot-wave rendering style, switched from the hero corner
/// pill and persisted in `app_settings` under `hero_wave_style`.
/// Retained as the hero fallback when the photo background asset
/// is unavailable (progress §61).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeroWaveStyle {
    Halftone,
    Dithered,
    Ascii,
}

#[allow(dead_code)]
impl HeroWaveStyle {
    fn parse(s: &str) -> Self {
        match s {
            "dithered" => Self::Dithered,
            "ascii" => Self::Ascii,
            _ => Self::Halftone,
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::Halftone => "halftone",
            Self::Dithered => "dithered",
            Self::Ascii => "ascii",
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::Halftone => "Dots",
            Self::Dithered => "Dither",
            Self::Ascii => "ASCII",
        }
    }

    const ALL: [Self; 3] = [Self::Halftone, Self::Dithered, Self::Ascii];
}

/// Which shortcut a Settings capture box records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShortcutTarget {
    Meeting,
}

/// Audio source enumeration result from the refresh thread.
enum AudioRefreshResult {
    Mic(Vec<audio::MicSource>, Option<String>),
    Sys(Vec<audio::SystemSource>, Option<String>),
}

/// What the confirmation modal is asking about.
#[derive(Clone, Copy)]
enum ConfirmKind {
    Tag,
    Meeting,
    Meetings,
}

/// Pending destructive action awaiting confirmation.
#[derive(Clone)]
struct ConfirmState {
    kind: ConfirmKind,
    ids: Vec<i64>,
    /// Tag name or meeting title shown in the message (empty for groups).
    title: String,
}

/// Per-segment formatting lives in `store::SegFmt` (v2 byte-range
/// spans, legacy whole-segment values still parse). Persisted in
/// app_settings as `segfmt-<seg_id>`; the transcript UI renders the
/// spans with `StyledText` and Markdown export wraps them in
/// `store::export_meeting_md`.

/// In-progress drag text selection inside one segment: byte anchor
/// and current end, plus overlay rects relative to the segment text
/// wrapper (x, y, w, h in px, one rect per wrapped sub-line).
struct SegDrag {
    seg_id: i64,
    anchor: usize,
    current: usize,
    rects: Vec<(f32, f32, f32, f32)>,
}

/// Finalised drag selection (mouse up with a non-empty range). The
/// capsule acts on `start..end`; without this the capsule acts on
/// the whole segment. Rects are wrapper-relative like `SegDrag`.
struct SegRangeSel {
    seg_id: i64,
    start: usize,
    end: usize,
    rects: Vec<(f32, f32, f32, f32)>,
    /// Capsule left offset relative to the segment row, when known.
    capsule_left: Option<f32>,
}

pub struct AppView {
    recording: bool,
    paused: bool,
    view: View,
    /// Meetings matching the current search/tag/sort filter.
    meetings: Vec<store::Meeting>,
    /// All tags with counts and styles, sorted by name.
    tags_list: Vec<store::TagInfo>,
    /// Active tag filter (`None` = All).
    tag_filter: Option<i64>,
    sort: store::MeetingSort,
    /// Last search text, cached so store reloads need no `cx`.
    search_query: String,
    /// Distinct-speaker count per meeting id (for home rows).
    speaker_counts: std::collections::HashMap<i64, usize>,
    /// Library stats over every meeting, unfiltered.
    stats_total: i64,
    stats_total_secs: i64,
    stats_this_week: i64,
    /// Words across every stored segment (hero sentence).
    stats_words: usize,
    /// Hero dot-wave rendering style (persisted in app_settings).
    hero_style: HeroWaveStyle,
    /// Zero-based table page (10 meetings per page).
    page: usize,
    /// Sort dropdown anchor (click x, y) in window coords.
    sort_menu: Option<(f32, f32)>,
    /// Row whose trash icon is hovered; drives its rose icon color.
    hovered_delete: Option<i64>,
    /// Row whose download icon is hovered; drives its green icon color.
    hovered_export: Option<i64>,
    /// Group-selected meeting ids, in click order (bottom pill actions).
    selected_ids: Vec<i64>,
    /// Group tag-assign panel visibility (above the bottom pill).
    group_tag_open: bool,
    /// Settings pop-over panel visibility.
    settings_open: bool,
    /// Meeting whose tag-assign strip is expanded, if any.
    expanded_tags_for: Option<i64>,
    /// Inline creator open inside the transcript tags popover.
    tag_popover_creating: bool,
    /// Colour/icon picked inside the tags popover creator.
    popover_tag_color: String,
    popover_tag_icon: String,
    /// True while `segments` shows the live meeting (results may
    /// append); false when a stored meeting is open during recording.
    showing_live: bool,
    /// Last export result, shown as a quiet status line.
    status_msg: Option<String>,
    /// (message, first-seen instant) for status expiry in the poll.
    status_seen: Option<(String, Instant)>,
    /// Success toast (title, body, shown-at instant); expires in the poll.
    toast: Option<(String, String, Instant)>,
    capture: Option<audio::LiveCapture>,
    rx: Option<std::sync::mpsc::Receiver<audio::Utterance>>,
    segments: Vec<ShownSeg>,
    /// Transcription worker thread channel (jobs out, results back).
    /// Engines and echo-dedupe history live on the worker so the UI
    /// thread never blocks on inference.
    worker_tx: Option<std::sync::mpsc::Sender<TranscribeJob>>,
    result_rx: Option<std::sync::mpsc::Receiver<TranscribeResult>>,
    jobs_sent: u64,
    results_received: u64,
    /// True when the unified streaming worker owns this meeting
    /// (frames flow reader → worker; `rx`/`bufs` are unused).
    streaming: bool,
    /// Seconds already on the clock when resuming a just-stopped meeting.
    resume_offset_secs: f64,
    selected: Option<i64>,
    current_meeting: Option<i64>,
    started_at: Option<Instant>,
    note: String,
    scroll: ScrollHandle,
    list_scroll: ScrollHandle,
    search: Entity<InputState>,
    search_sub: Subscription,
    /// Meeting currently being renamed inline in the transcript header, if any.
    editing: Option<i64>,
    rename_input: Entity<InputState>,
    rename_sub: Subscription,
    devices: (String, String),
    /// Enumerated microphone sources for the mic selector.
    mic_sources: Vec<audio::MicSource>,
    /// Default source target (serial) for marking the default chip.
    mic_default: Option<String>,
    /// Selected mic source serial; `None` means the system default.
    selected_mic: Option<String>,
    /// Enumerated system-audio targets for the Settings selector.
    sys_sources: Vec<audio::SystemSource>,
    /// Default system target (serial) for marking the default chip.
    sys_default: Option<String>,
    /// Selected system target serial; `None` means the default sink.
    selected_sys: Option<String>,
    /// Open Audio-section dropdown: `Some("mic")`, `Some("sys")`.
    audio_dropdown: Option<&'static str>,
    /// Audio source refresh in flight (kind); the result lands in
    /// `audio_refresh_result` and the poll loop applies it.
    audio_refreshing: Option<&'static str>,
    audio_refresh_result: Arc<std::sync::Mutex<Option<AudioRefreshResult>>>,
    /// Bumped when a refresh lands so dropdown rows re-animate.
    audio_refresh_gen: u64,
    /// Throwaway capture feeding the Audio meters while that page
    /// is open and nothing else captures.
    meter_capture: Option<audio::LiveCapture>,
    meter_rx: Option<std::sync::mpsc::Receiver<audio::Utterance>>,
    /// Set when starting the meter preview failed (avoids retries).
    meter_failed: bool,
    /// New-tag input inside an expanded assign strip.
    tag_input: Entity<InputState>,
    /// Segment currently selected in the transcript (its
    /// formatting capsule is showing), if any.
    selected_segment: Option<i64>,
    /// Per-segment formatting by segment id, from app_settings
    /// (`segfmt-<seg_id>`).
    seg_formats: std::collections::HashMap<i64, store::SegFmt>,
    /// Styled-text layouts by segment id, refreshed every render so
    /// drag hit-testing uses the last painted measurement.
    seg_text_layouts: Rc<std::cell::RefCell<std::collections::HashMap<i64, TextLayout>>>,
    /// Segment text wrapper bounds by segment id (from on_prepaint).
    seg_text_bounds:
        Rc<std::cell::RefCell<std::collections::HashMap<i64, Bounds<Pixels>>>>,
    /// Segment row bounds by segment id (from on_prepaint); used to
    /// anchor the capsule near a range selection.
    seg_row_bounds:
        Rc<std::cell::RefCell<std::collections::HashMap<i64, Bounds<Pixels>>>>,
    /// Drag text selection in progress, if any.
    drag_sel: Option<SegDrag>,
    /// Finalised range selection the capsule acts on, if any.
    sel_range: Option<SegRangeSel>,
    /// Set when a drag finalised on mouse-up: the click that follows
    /// the same press must not toggle or clear the selection again.
    seg_click_suppress: bool,
    /// Per-meeting per-speaker custom names/pictures, from
    /// app_settings (`spk-name-<mid>-<slug>` / `spk-avatar-...`).
    speaker_names: std::collections::HashMap<(i64, String), String>,
    speaker_avatars: std::collections::HashMap<(i64, String), String>,
    /// Inline editor for a speaker's name (transcript header).
    other_name_input: Entity<InputState>,
    _other_name_sub: Subscription,
    /// Stored speaker label currently being edited, if any.
    editing_speaker: Option<String>,
    /// Staged preset avatar in the speaker editor (None = initials).
    speaker_edit_avatar: Option<String>,
    /// New-tag input on the Settings page.
    settings_tag_input: Entity<InputState>,
    _settings_tag_sub: Subscription,
    /// Colour/icon keys picked for the next Settings tag.
    new_tag_color: String,
    new_tag_icon: String,
    /// New-tag creation modal open (Tags section).
    tag_modal_open: bool,
    /// Existing tag being edited in the modal; `None` = creating.
    tag_editing: Option<i64>,
    /// Pending delete awaiting confirmation (see confirm_modal).
    confirm: Option<ConfirmState>,
    /// Active Settings modal section: 0 Profile, 1 Audio, 2 Tags,
    /// 3 Shortcut.
    settings_tab: usize,
    /// User's display name from Profile settings (local only).
    profile_name: String,
    /// Decoded profile picture, when one is set.
    profile_image: Option<Arc<gpui_kit::Image>>,
    /// Default-avatar preset key, when chosen instead of a picture.
    profile_preset: Option<String>,
    /// Staged avatar changes, applied only by Save profile. Outer
    /// `Some` means a change is staged; inner `None` is removal
    /// (picture) or the neutral placeholder (preset).
    profile_image_draft: Option<Option<Arc<gpui_kit::Image>>>,
    /// Source file to copy in on save, for a staged new picture.
    profile_image_draft_src: Option<std::path::PathBuf>,
    profile_preset_draft: Option<Option<String>>,
    /// Cropped PNG bytes staged by the crop modal (saved as-is).
    profile_image_draft_bytes: Option<Vec<u8>>,
    /// Crop-photo modal state (opened after picking a raster image).
    crop_open: bool,
    crop_bytes: Option<Vec<u8>>,
    crop_view: Option<Entity<CropView>>,
    crop_panel_press: bool,
    /// Set during capture when a mouse press starts on a modal
    /// text input; the panel's bubble handler blurs every other
    /// press in the modal (see `settings_modal`).
    modal_input_press: bool,
    /// Profile name field on the Profile settings section.
    profile_name_input: Entity<InputState>,
    _profile_name_sub: Subscription,
    /// Scroll handle for the Settings column.
    settings_scroll: ScrollHandle,
    /// Canonical meeting-toggle shortcut (`super+m` by default).
    shortcut: String,
    /// Auto-detect meetings toggle (Settings). ON by default; see
    /// `store::auto_detect_enabled` and `save_auto_detect`.
    auto_detect_meetings: bool,
    /// Capture target between "Change shortcut" and the next
    /// valid/escaped combo.
    shortcut_capturing: Option<ShortcutTarget>,
    /// Focus handle for the meeting capture box.
    shortcut_focus: FocusHandle,
    /// Dummy focus target on the root frame. A capture-phase mouse-down
    /// handler moves focus here so text inputs (e.g. search) blur when
    /// the click lands outside them; a click inside an input re-focuses
    /// that input right after, in the target phase.
    root_focus: FocusHandle,
    _ticks: Option<Task<()>>,
    auto_task: Option<Task<()>>,
    _poll: Option<Task<()>>,
    /// One-shot delayed `malloc_trim` after startup transients
    /// (font scan, first-frame shader/image work) settle; see
    /// `trim_malloc`.
    _idle_trim: Option<Task<()>>,
    capsule_stop_requested: Arc<AtomicBool>,
    /// Desired paused state from the capsule ("pause"/"resume"
    /// file intent); None when no unconsumed intent is pending.
    capsule_pause_intent: Arc<std::sync::Mutex<Option<bool>>>,
    capsule_paused: Arc<AtomicBool>,
    paused_total_ms: Arc<AtomicU64>,
    pause_started_ms: Arc<AtomicU64>,
    bufs: std::collections::HashMap<&'static str, PendingChunk>,
    capsule_writer_stop: Arc<AtomicBool>,
    capsule_writer: Option<std::thread::JoinHandle<()>>,
    update_state: updater::UpdateState,
    _update_task: Option<Task<()>>,
}

/// Lowercase, punctuation-free, single-spaced text for echo matching.
fn norm_text(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Echo test on normalized texts: exact, containment, token overlap, or a
/// near-identical short fragment ("lake" for "like").
fn is_echo(you: &str, other: &str) -> bool {
    if you.is_empty() || other.is_empty() {
        return false;
    }
    if you == other {
        return true;
    }
    let a: Vec<&str> = you.split_whitespace().collect();
    let b: Vec<&str> = other.split_whitespace().collect();
    let contains = |hay: &[&str], needle: &[&str]| -> bool {
        !needle.is_empty()
            && needle.len() <= hay.len()
            && hay.windows(needle.len()).any(|w| w == needle)
    };
    if contains(&a, &b) || contains(&b, &a) {
        return true;
    }
    // Multiset token overlap relative to the shorter line: catches
    // garbled crosstalk copies ("oh my fellow america and your
    // country" vs the clean system line) that Jaccard misses when
    // the clean line is much longer.
    let mut counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for t in &b {
        *counts.entry(*t).or_insert(0) += 1;
    }
    let mut inter = 0usize;
    for t in &a {
        if let Some(c) = counts.get_mut(*t) {
            if *c > 0 {
                *c -= 1;
                inter += 1;
            }
        }
    }
    let min_len = a.len().min(b.len());
    if min_len >= 2 && inter as f64 / min_len as f64 >= 0.7 {
        return true;
    }
    if b.len() <= 2 {
        for ob in &b {
            if ob.chars().count() < 4 {
                continue;
            }
            for ya in &a {
                if ya.chars().count() >= 4 && levenshtein(ob, ya) <= 1 {
                    return true;
                }
            }
        }
    }
    false
}

/// Zinc-100: the primary icon/text tint on dark surfaces. Matches the
/// selected-row title color (hsla lightness 0.96) used across the app.
fn zinc_100() -> Hsla {
    gpui_kit::hsla(0.0, 0.0, 0.96, 1.0)
}

/// Thin always-visible zinc scrollbar overlaid on a scroll area's right edge.
fn scroll_bar(handle: &ScrollHandle) -> AnyElement {
    div()
        .absolute()
        .top_0()
        .right_0()
        .h_full()
        .child(
            Scrollbar::vertical(handle)
                .mode(ScrollbarMode::Always)
                .styles(|s| {
                    s.track(|st| st.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)))
                        .thumb(|st| st.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.20)))
                        .thumb_hover(|st| st.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.38)))
                        .thumb_active(|st| st.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.55)))
                }),
        )
        .into_any_element()
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn fmt_elapsed(d: Duration) -> String {
    let s = d.as_secs();
    format!("{:02}:{:02}", s / 60, s % 60)
}

fn capsule_state_path() -> std::path::PathBuf {
    store::data_dir().join("capsule-state.json")
}

fn capsule_stop_path() -> std::path::PathBuf {
    store::data_dir().join("capsule-stop")
}

fn capsule_pause_path() -> std::path::PathBuf {
    store::data_dir().join("capsule-pause")
}

fn toggle_path() -> std::path::PathBuf {
    store::data_dir().join("meeting-toggle")
}

fn start_path() -> std::path::PathBuf {
    store::data_dir().join("meeting-start")
}

fn mic_target_path() -> std::path::PathBuf {
    store::data_dir().join("mic-target")
}

/// Persisted mic selection (source serial, empty file = system default).
fn load_selected_mic() -> Option<String> {
    let text = std::fs::read_to_string(mic_target_path()).ok()?;
    let serial = text.trim();
    if serial.is_empty() {
        None
    } else {
        Some(serial.to_string())
    }
}

fn save_selected_mic(selected: &Option<String>) {
    let _ = std::fs::create_dir_all(store::data_dir());
    let _ = std::fs::write(mic_target_path(), selected.as_deref().unwrap_or(""));
}

fn system_target_path() -> std::path::PathBuf {
    store::data_dir().join("system-target")
}

/// Persisted system-audio selection (sink/monitor serial, empty file
/// = default sink). Mirrors the mic-target persistence exactly.
fn load_selected_sys() -> Option<String> {
    let text = std::fs::read_to_string(system_target_path()).ok()?;
    let serial = text.trim();
    if serial.is_empty() {
        None
    } else {
        Some(serial.to_string())
    }
}

fn save_selected_sys(selected: &Option<String>) {
    let _ = std::fs::create_dir_all(store::data_dir());
    let _ = std::fs::write(system_target_path(), selected.as_deref().unwrap_or(""));
}

// ===== Tag and avatar palettes =====

/// Stored colour key -> (hue in turns, saturation, lightness) for
/// the muted solid used by tag pills, swatches and preset avatars.
fn palette_hsl(key: &str) -> (f32, f32, f32) {
    match key {
        "sky" => (0.575, 0.48, 0.54),
        "teal" => (0.475, 0.40, 0.50),
        "green" => (0.400, 0.38, 0.50),
        "amber" => (0.105, 0.50, 0.54),
        "orange" => (0.068, 0.52, 0.54),
        "rose" => (0.975, 0.48, 0.58),
        "violet" => (0.735, 0.42, 0.58),
        _ => (0.0, 0.0, 0.68),
    }
}

/// Square preview size (px) in the crop-photo modal.
const CROP_BOX: f32 = 360.;

/// Selectable tag colours (stored key, picker label).
const TAG_COLORS: [(&str, &str); 8] = [
    ("zinc", "Zinc"),
    ("sky", "Sky"),
    ("teal", "Teal"),
    ("green", "Green"),
    ("amber", "Amber"),
    ("orange", "Orange"),
    ("rose", "Rose"),
    ("violet", "Violet"),
];

/// Soft desaturated ink used for tag text and icons on a tint wash.
fn tag_ink(key: &str) -> gpui_kit::Hsla {
    let (h, sat, _) = palette_hsl(key);
    gpui_kit::hsla(h, sat.min(0.52), 0.75, 1.0)
}

/// Subtle translucent wash behind a tag pill or swatch label.
fn tag_tint(key: &str, alpha: f32) -> gpui_kit::Hsla {
    if key == "zinc" || !TAG_COLORS.iter().any(|(k, _)| *k == key) {
        return gpui_kit::hsla(0.0, 0.0, 1.0, alpha * 0.5);
    }
    let (h, sat, light) = palette_hsl(key);
    gpui_kit::hsla(h, sat, light, alpha)
}

/// Solid colour for picker swatches.
fn tag_swatch(key: &str) -> gpui_kit::Hsla {
    let (h, sat, _) = palette_hsl(key);
    let light = if key == "zinc" { 0.45 } else { 0.54 };
    gpui_kit::hsla(h, (sat * 1.15).min(0.58), light, 1.0)
}

/// Default-avatar preset keys (same palette as tags).
#[allow(dead_code)]
const PROFILE_PRESETS: [&str; 8] = [
    "zinc", "sky", "teal", "green", "amber", "orange", "rose", "violet",
];

/// Bundled preset avatars (stored key, asset path): DiceBear
/// Bears and Landscape, five each, fetched as local SVG files.
const BUNDLED_AVATARS: [(&str, &str); 10] = [
    ("dicebear-bears-01", "avatars/dicebear-bears-01.svg"),
    ("dicebear-bears-02", "avatars/dicebear-bears-02.svg"),
    ("dicebear-bears-03", "avatars/dicebear-bears-03.svg"),
    ("dicebear-bears-04", "avatars/dicebear-bears-04.svg"),
    ("dicebear-bears-05", "avatars/dicebear-bears-05.svg"),
    ("dicebear-landscape-01", "avatars/dicebear-landscape-01.svg"),
    ("dicebear-landscape-02", "avatars/dicebear-landscape-02.svg"),
    ("dicebear-landscape-03", "avatars/dicebear-landscape-03.svg"),
    ("dicebear-landscape-04", "avatars/dicebear-landscape-04.svg"),
    ("dicebear-landscape-05", "avatars/dicebear-landscape-05.svg"),
];

/// Asset path for a bundled-avatar preset key, when it is one.
fn bundled_avatar_path(key: &str) -> Option<&'static str> {
    BUNDLED_AVATARS
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, p)| *p)
}

/// (background, glyph) colours for a preset avatar circle.
fn preset_colors(key: &str) -> (gpui_kit::Hsla, gpui_kit::Hsla) {
    if key == "zinc" {
        (gpui_kit::hsla(0.0, 0.0, 0.24, 1.0), gpui_kit::hsla(0.0, 0.0, 0.82, 1.0))
    } else {
        let (h, sat, _) = palette_hsl(key);
        (
            gpui_kit::hsla(h, sat * 0.75, 0.30, 1.0),
            gpui_kit::hsla(h, sat * 0.40, 0.90, 1.0),
        )
    }
}

/// Tag icon picker: official Hugeicons glyph keys covering the
/// usual meeting categories (stored key, picker label).
const TAG_ICONS: [(&str, &str); 20] = [
    ("tag", "General"),
    ("mic", "Interview"),
    ("briefcase", "Work"),
    ("users", "Meeting"),
    ("book", "Study"),
    ("graduation", "Exam"),
    ("notebook", "Notes"),
    ("presentation", "Lecture"),
    ("video", "Online call"),
    ("phone", "Phone call"),
    ("bulb", "Idea"),
    ("chat", "Discussion"),
    ("search", "Research"),
    ("star", "Review"),
    ("target", "Goals"),
    ("clipboard", "Tasks"),
    ("folder", "Archive"),
    ("headphones", "Listening"),
    ("globe", "Online"),
    ("doc", "Document"),
];

/// Icon key for a stored tag style (plain tags use the tag glyph).
fn tag_icon_key(icon: &str) -> &str {
    if icon.is_empty() {
        "tag"
    } else {
        icon
    }
}

// ===== Meeting-toggle shortcut (Settings) =====

/// Fallback when `shortcut.txt` is missing or invalid.
const DEFAULT_SHORTCUT: &str = "super+m";

fn shortcut_path() -> std::path::PathBuf {
    store::data_dir().join("shortcut.txt")
}

/// Named keys accepted in a stored shortcut, beyond single characters.
const SHORTCUT_NAMED_KEYS: &[&str] = &[
    "space", "minus", "equal", "comma", "period", "slash", "backslash", "semicolon",
    "apostrophe", "bracketleft", "bracketright", "grave",
];

/// Validate and canonicalize a shortcut string such as `"Super+M"`,
/// `"ctrl+alt+k"` or `"shift+super+space"` into the stored form:
/// modifiers in ctrl/alt/super/shift order, lower-case key last
/// (`"super+m"`). Returns `None` without at least one modifier or a
/// printable key (single character or a known named key).
fn parse_shortcut(raw: &str) -> Option<String> {
    let text = raw.trim().to_lowercase();
    if text.is_empty() {
        return None;
    }
    let parts: Vec<&str> = text.split('+').collect();
    let key = parts[parts.len() - 1];
    let key_ok = (key.chars().count() == 1
        && !key.chars().next().unwrap().is_whitespace()
        && key != "+")
        || SHORTCUT_NAMED_KEYS.contains(&key);
    if !key_ok || parts.len() < 2 {
        return None;
    }
    let mut seen = [false; 4]; // ctrl, alt, super, shift
    for m in &parts[..parts.len() - 1] {
        let idx = match *m {
            "ctrl" | "control" => 0,
            "alt" => 1,
            "super" | "meta" | "cmd" | "command" | "win" => 2,
            "shift" => 3,
            _ => return None,
        };
        seen[idx] = true;
    }
    let names = ["ctrl", "alt", "super", "shift"];
    let mut out: Vec<&str> = names.iter().copied().zip(seen).filter(|(_, on)| *on).map(|(n, _)| n).collect();
    if out.is_empty() {
        return None;
    }
    out.push(key);
    Some(out.join("+"))
}

/// Stored shortcut (`shortcut.txt`), falling back to `super+m` when
/// the file is missing or holds an invalid combo.
fn load_shortcut() -> String {
    std::fs::read_to_string(shortcut_path())
        .ok()
        .and_then(|t| parse_shortcut(&t))
        .unwrap_or_else(|| DEFAULT_SHORTCUT.to_string())
}

fn save_shortcut(shortcut: &str) {
    let _ = std::fs::create_dir_all(store::data_dir());
    let _ = std::fs::write(shortcut_path(), format!("{shortcut}\n"));
}

// ===== Auto-detect meetings toggle (Settings) =====
// Source of truth is the SQLite `auto_detect_meetings` setting
// (missing = ON). The watcher is a separate binary with no SQLite
// dependency in its poll loop, so the app mirrors the value to
// `auto-detect.txt` (`on`/`off`) in the data dir — the same pattern
// as `shortcut.txt`. The watcher only reads the mirror; it never
// writes it, so it can never override a setting changed here.
// When OFF the watcher exits at startup or within one poll; when
// turned back ON here, `ensure_watcher_running` respawns it.
// Shortcut sync choice: with the watcher off, hand-edits to
// `shortcut.txt` are not re-applied to GNOME until the watcher runs
// again, but changing the shortcut here still applies immediately
// (see `apply_shortcut_change`).

fn auto_detect_path() -> std::path::PathBuf {
    store::data_dir().join("auto-detect.txt")
}

/// Mirror value as the watcher sees it: missing/unparseable = ON.
fn load_auto_detect_mirror() -> bool {
    match std::fs::read_to_string(auto_detect_path()) {
        Ok(text) => match text.trim().to_lowercase().as_str() {
            "off" | "0" | "false" | "no" => false,
            _ => true,
        },
        Err(_) => true,
    }
}

fn save_auto_detect(on: bool) {
    let _ = std::fs::create_dir_all(store::data_dir());
    let _ = std::fs::write(auto_detect_path(), if on { "on\n" } else { "off\n" });
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        let Ok(out) = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
        else {
            return false;
        };
        String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
}

/// True while a watcher process from `watcher.pid` still exists.
fn watcher_running() -> bool {
    let Ok(text) = std::fs::read_to_string(store::data_dir().join("watcher.pid")) else {
        return false;
    };
    match text.trim().parse::<u32>() {
        Ok(pid) => pid_alive(pid),
        Err(_) => false,
    }
}

/// Start the sibling watcher binary unless one is already running.
/// No-op when the sibling is not found (e.g. dev runs by file name);
/// the watcher gate still exits promptly if auto-detect is off again.
fn ensure_watcher_running() {
    if watcher_running() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let Some(dir) = exe.parent() else {
        return;
    };
    let watcher_name = if cfg!(target_os = "windows") {
        "opendialogue-watcher.exe"
    } else {
        "opendialogue-watcher"
    };
    let watcher = dir.join(watcher_name);
    let watcher = if watcher.exists() {
        watcher
    } else {
        let legacy = dir.join("neverland-watcher");
        if legacy.exists() {
            legacy
        } else {
            return;
        }
    };
    let _ = std::process::Command::new(watcher)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Human label for a canonical shortcut: `"super+m"` -> `"Super+M"`.
fn shortcut_label(shortcut: &str) -> String {
    shortcut
        .split('+')
        .map(|p| {
            if p.len() == 1 {
                p.to_uppercase()
            } else {
                let mut c = p.chars();
                match c.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + c.as_str(),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join("+")
}

/// GNOME custom-keybinding form: `"ctrl+alt+k"` -> `"<Ctrl><Alt>k"`.
fn shortcut_to_gnome_binding(shortcut: &str) -> String {
    let mut out = String::new();
    let parts: Vec<&str> = shortcut.split('+').collect();
    for m in &parts[..parts.len().saturating_sub(1)] {
        out.push_str(match *m {
            "ctrl" => "<Ctrl>",
            "alt" => "<Alt>",
            "super" => "<Super>",
            "shift" => "<Shift>",
            _ => "",
        });
    }
    if let Some(key) = parts.last() {
        out.push_str(match *key {
            "," => "comma",
            "." => "period",
            "-" => "minus",
            "=" => "equal",
            "/" => "slash",
            "\\" => "backslash",
            ";" => "semicolon",
            "'" => "apostrophe",
            "[" => "bracketleft",
            "]" => "bracketright",
            "`" => "grave",
            other => other,
        });
    }
    out
}

/// Shortcut combo recorded from a GPUI keystroke, canonicalized via
/// `parse_shortcut`. Pure modifier presses and non-printable keys
/// (escape, tab, function keys, ...) record nothing.
fn capture_shortcut_from_keystroke(keystroke: &Keystroke) -> Option<String> {
    let mods = &keystroke.modifiers;
    let mut parts: Vec<String> = Vec::new();
    if mods.control {
        parts.push("ctrl".to_string());
    }
    if mods.alt {
        parts.push("alt".to_string());
    }
    if mods.platform {
        parts.push("super".to_string());
    }
    if mods.shift {
        parts.push("shift".to_string());
    }
    if parts.is_empty() {
        return None;
    }
    let key = keystroke.key.trim().to_lowercase();
    let is_modifier_key = matches!(
        key.as_str(),
        "ctrl" | "control" | "alt" | "shift" | "super" | "meta" | "command" | "cmd"
            | "function" | "capslock" | "fn"
    );
    let printable = key == "space"
        || (key.chars().count() == 1 && !key.chars().next().unwrap().is_whitespace());
    if is_modifier_key || !printable {
        return None;
    }
    parts.push(key);
    parse_shortcut(&parts.join("+"))
}

fn gsettings_get(schema: &str, key: &str) -> Option<String> {
    let out = std::process::Command::new("gsettings")
        .args(["get", schema, key])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn gsettings_set(schema: &str, key: &str, value: &str) -> bool {
    std::process::Command::new("gsettings")
        .args(["set", schema, key, value])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn gsettings_unquote(raw: &str) -> String {
    raw.trim().trim_matches('\'').to_string()
}

/// Apply `shortcut` to GNOME's custom keybindings so the shell runs
/// `<this binary> --toggle-meeting`. Reuses the existing OpenDialogue
/// entry when one is found (by command, name, or a binding already
/// equal to the wanted one — the pre-existing `path0` Super+M entry
/// has empty name/command); otherwise creates
/// `.../custom-keybindings/opendialogue-toggle/`. The background
/// watcher re-applies the same file on its poll loop, so an edited
/// `shortcut.txt` is honored even while this window is closed; no
/// GNOME Shell restart is needed for a custom keybinding change.
/// Returns whether the binding was written.
fn apply_shortcut_gsettings(shortcut: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        let _ = shortcut;
        return true;
    }
    #[cfg(not(target_os = "windows"))]
    {
    let exe = std::env::current_exe()
        .unwrap_or_else(|_| std::path::PathBuf::from("opendialogue"));
    // The watcher binary applies the sibling app binary; when this
    // app applies it, current_exe already is that binary. Normalize
    // so a watcher-shaped exe name still points at the app.
    let app = if exe
        .file_name()
        .map(|n| n == "opendialogue-watcher" || n == "neverland-watcher")
        .unwrap_or(false)
    {
        exe.parent()
            .map(|d| {
                let modern = d.join("opendialogue");
                if modern.exists() {
                    modern
                } else {
                    d.join("neverland-meetings")
                }
            })
            .filter(|p| p.exists())
            .unwrap_or(exe.clone())
    } else {
        exe
    };
    let command = format!("{} --toggle-meeting", app.display());
    let binding = shortcut_to_gnome_binding(shortcut);
    let list_schema = "org.gnome.settings-daemon.plugins.media-keys";
    let entry_prefix = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/";
    let list_raw = gsettings_get(list_schema, "custom-keybindings").unwrap_or_default();
    let paths: Vec<String> = list_raw
        .trim_matches(['[', ']'])
        .split(',')
        .map(|p| gsettings_unquote(p.trim()))
        .filter(|p| !p.is_empty())
        .collect();
    let mut chosen: Option<String> = None;
    for path in &paths {
        let schema = format!("{list_schema}.custom-keybinding:{path}");
        let name = gsettings_unquote(&gsettings_get(&schema, "name").unwrap_or_default());
        let cmd = gsettings_unquote(&gsettings_get(&schema, "command").unwrap_or_default());
        let bind = gsettings_unquote(&gsettings_get(&schema, "binding").unwrap_or_default());
        if cmd.contains("opendialogue")
            || cmd.contains("neverland-meetings")
            || name.to_lowercase().contains("opendialogue")
            || name.to_lowercase().contains("neverland")
            || bind.eq_ignore_ascii_case(&binding)
        {
            chosen = Some(path.clone());
            break;
        }
    }
    let path = match chosen {
        Some(p) => p,
        None => {
            let p = format!("{entry_prefix}opendialogue-toggle/");
            if !paths.iter().any(|x| x == &p) {
                let joined = paths
                    .iter()
                    .cloned()
                    .chain(std::iter::once(p.clone()))
                    .map(|x| format!("'{x}'"))
                    .collect::<Vec<_>>()
                    .join(", ");
                if !gsettings_set(list_schema, "custom-keybindings", &format!("[{joined}]")) {
                    return false;
                }
            }
            p
        }
    };
    let schema = format!("{list_schema}.custom-keybinding:{path}");
    gsettings_set(&schema, "name", "'Toggle OpenDialogue meeting'")
        && gsettings_set(&schema, "command", &format!("'{command}'"))
        && gsettings_set(&schema, "binding", &format!("'{binding}'"))
    }
}

fn instance_pidfile() -> std::path::PathBuf {
    store::data_dir().join("app.pid")
}

/// Pid of the live app instance from the pid file, if that process exists.
fn running_instance() -> Option<u32> {
    let text = std::fs::read_to_string(instance_pidfile()).ok()?;
    let pid: u32 = text.trim().parse().ok()?;
    if pid_alive(pid) {
        Some(pid)
    } else {
        None
    }
}

/// Claim this process as the single app instance.
fn claim_instance() -> bool {
    let own = std::process::id();
    if let Some(pid) = running_instance() {
        if pid != own {
            return false;
        }
    }
    let dir = store::data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(instance_pidfile(), own.to_string());
    true
}

/// Publish recording state for the capsule extension at ~10 Hz.
/// Written atomically (tmp file + rename) so the reader never sees halves.
fn write_capsule_state(recording: bool, mic: f32, sys: f32, secs: u64, paused: bool) {
    let dir = store::data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let body = format!(
        "{{\"recording\":{},\"paused\":{},\"mic\":{:.4},\"sys\":{:.4},\"secs\":{}}}",
        recording, paused, mic, sys, secs
    );
    let tmp = dir.join("capsule-state.json.tmp");
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, capsule_state_path());
    }
}

/// Crude filesystem slug for export filenames.
fn slugify(title: &str) -> String {
    let mut slug = String::new();
    let mut last_dash = true;
    for ch in title.chars() {
        if ch.is_alphanumeric() {
            for lower in ch.to_lowercase() {
                slug.push(lower);
            }
            last_dash = false;
        } else if !last_dash {
            slug.push('-');
            last_dash = true;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() { "meeting".to_string() } else { slug }
}

/// Total transcribed time for the stats chip: "1h 05m" or "12m 34s".
/// 48210 -> "48,210" for the hero sentence.
fn fmt_words(words: usize) -> String {
    let digits = words.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn fmt_total(secs: i64) -> String {
    let s = secs.max(0);
    if s >= 3600 {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}s", s)
    }
}

fn sort_label(sort: store::MeetingSort) -> &'static str {
    match sort {
        store::MeetingSort::Newest => "Newest",
        store::MeetingSort::Oldest => "Oldest",
        store::MeetingSort::Longest => "Longest",
        store::MeetingSort::Shortest => "Shortest",
        store::MeetingSort::TitleAsc => "A–Z",
    }
}

/// Cover-fit display size of the crop image in the square
/// preview box at a zoom factor: (width, height, scale).
fn crop_display_dims(iw: u32, ih: u32, zoom: f32) -> (f32, f32, f32) {
    let iw = iw.max(1) as f32;
    let ih = ih.max(1) as f32;
    let scale = (CROP_BOX / iw).max(CROP_BOX / ih) * zoom;
    (iw * scale, ih * scale, scale)
}

/// Smallest zoom: the whole-source fit zoom (the aspect ratio),
/// but never above 0.35 — a square source's fit zoom IS its cover
/// zoom (1.0), which would leave zoom-out with nothing to do and
/// the figure locked overflowing the circular crop.
fn crop_min_zoom(iw: u32, ih: u32) -> f32 {
    let (iw, ih) = (iw.max(1) as f32, ih.max(1) as f32);
    (iw.min(ih) / iw.max(ih)).min(0.35).clamp(0.05, 1.0)
}

/// Clamp a preview offset. At cover zoom the offset range is
/// [CROP_BOX-d, 0] (image fills the box); zoomed out below cover
/// it flips to [0, CROP_BOX-d] (letterbox padding), so the range
/// is always the ordered pair around zero.
fn clamp_crop_offset(iw: u32, ih: u32, zoom: f32, off: (f32, f32)) -> (f32, f32) {
    let (dw, dh, _) = crop_display_dims(iw, ih, zoom);
    let range = |d: f32| ((CROP_BOX - d).min(0.0), (CROP_BOX - d).max(0.0));
    let (xlo, xhi) = range(dw);
    let (ylo, yhi) = range(dh);
    (off.0.clamp(xlo, xhi), off.1.clamp(ylo, yhi))
}

/// The crop preview as its own view entity: mouse-move drags then
/// re-render only this subtree, not the whole window.
/// Source-space square crop rect for the current preview
/// framing: (x, y, side) in source pixels.
fn crop_rect(iw: u32, ih: u32, zoom: f32, off: (f32, f32)) -> (u32, u32, u32) {
    let (_, _, scale) = crop_display_dims(iw, ih, zoom);
    let (offx, offy) = clamp_crop_offset(iw, ih, zoom, off);
    let side_f = (CROP_BOX / scale).max(1.0);
    let x0 = ((-offx / scale).max(0.0).min((iw as f32 - side_f).max(0.0))) as u32;
    let y0 = ((-offy / scale).max(0.0).min((ih as f32 - side_f).max(0.0))) as u32;
    let side = (side_f as u32).min(iw - x0).min(ih - y0).max(1);
    (x0, y0, side)
}

/// New offset for a drag move: origin plus pointer travel since
/// the press, clamped so the image always covers the box.
fn drag_offset(
    dims: (u32, u32),
    zoom: f32,
    anchor: (f32, f32),
    origin: (f32, f32),
    pos: (f32, f32),
) -> (f32, f32) {
    clamp_crop_offset(
        dims.0,
        dims.1,
        zoom,
        (origin.0 + pos.0 - anchor.0, origin.1 + pos.1 - anchor.1),
    )
}

/// Zoom about the preview centre: returns the new zoom and the
/// offset that keeps the image point at the centre fixed.
fn zoomed_offset(
    dims: (u32, u32),
    zoom: f32,
    off: (f32, f32),
    factor: f32,
) -> (f32, (f32, f32)) {
    let (_, _, old_scale) = crop_display_dims(dims.0, dims.1, zoom);
    let centre_img = (
        (CROP_BOX / 2.0 - off.0) / old_scale,
        (CROP_BOX / 2.0 - off.1) / old_scale,
    );
    let zoom = (zoom * factor).clamp(crop_min_zoom(dims.0, dims.1), 4.0);
    let (_, _, new_scale) = crop_display_dims(dims.0, dims.1, zoom);
    (
        zoom,
        clamp_crop_offset(
            dims.0,
            dims.1,
            zoom,
            (
                CROP_BOX / 2.0 - centre_img.0 * new_scale,
                CROP_BOX / 2.0 - centre_img.1 * new_scale,
            ),
        ),
    )
}

/// Crop the square framing out of the source and resize it to a
/// square output of `out_size` pixels.
fn build_crop_preview(
    src: &image::DynamicImage,
    zoom: f32,
    off: (f32, f32),
    out_size: u32,
    filter: image::imageops::FilterType,
) -> image::DynamicImage {
    let (iw, ih) = (src.width(), src.height());
    let (dw, dh, scale) = crop_display_dims(iw, ih, zoom);
    if dw >= CROP_BOX - 0.01 && dh >= CROP_BOX - 0.01 {
        // Cover regime (zoom >= 1): the square crop, as before.
        let (x, y, side) = crop_rect(iw, ih, zoom, off);
        return src
            .crop_imm(x, y, side, side)
            .resize_exact(out_size, out_size, filter);
    }
    // Zoomed out: composite the visible source rect onto a
    // transparent square canvas, letterboxing the empty bands.
    let (offx, offy) = clamp_crop_offset(iw, ih, zoom, off);
    let sx0 = (-offx / scale).max(0.0);
    let sy0 = (-offy / scale).max(0.0);
    let sx1 = ((CROP_BOX - offx) / scale).min(iw as f32);
    let sy1 = ((CROP_BOX - offy) / scale).min(ih as f32);
    let mut canvas = image::RgbaImage::new(out_size, out_size);
    if sx1 > sx0 && sy1 > sy0 {
        let f = out_size as f32 / CROP_BOX;
        let (x0, y0) = (sx0 as u32, sy0 as u32);
        let w = ((sx1 - sx0).ceil() as u32).min(iw - x0).max(1);
        let h = ((sy1 - sy0).ceil() as u32).min(ih - y0).max(1);
        let rw = ((w as f32 * scale * f).round() as u32).max(1);
        let rh = ((h as f32 * scale * f).round() as u32).max(1);
        let resized = src
            .crop_imm(x0, y0, w, h)
            .resize_exact(rw, rh, filter)
            .to_rgba8();
        let dx = (offx * f + (x0 as f32) * scale * f).round() as i64;
        let dy = (offy * f + (y0 as f32) * scale * f).round() as i64;
        image::imageops::overlay(&mut canvas, &resized, dx, dy);
    }
    image::DynamicImage::ImageRgba8(canvas)
}

/// Build a square preview RGBA buffer from an already display-scaled
/// bitmap (`resized`), cropping at cover zoom or letterboxing below it.
fn crop_preview_rgba(
    resized: &image::DynamicImage,
    iw: u32,
    ih: u32,
    zoom: f32,
    off: (f32, f32),
    out_size: u32,
) -> image::RgbaImage {
    let (rw, rh) = (resized.width(), resized.height());
    let (offx, offy) = clamp_crop_offset(iw, ih, zoom, off);
    if rw >= out_size && rh >= out_size {
        let x = ((-offx).round().max(0.0) as u32).min(rw - out_size);
        let y = ((-offy).round().max(0.0) as u32).min(rh - out_size);
        return resized.crop_imm(x, y, out_size, out_size).to_rgba8();
    }
    let mut canvas = image::RgbaImage::new(out_size, out_size);
    let dx = offx.round() as i32;
    let dy = offy.round() as i32;
    let (sx0, sy0) = ((-dx).max(0) as u32, (-dy).max(0) as u32);
    let (dx0, dy0) = (dx.max(0) as u32, dy.max(0) as u32);
    let cw = rw.saturating_sub(sx0).min(out_size.saturating_sub(dx0));
    let ch = rh.saturating_sub(sy0).min(out_size.saturating_sub(dy0));
    if cw > 0 && ch > 0 {
        let sub = resized.crop_imm(sx0, sy0, cw, ch).to_rgba8();
        image::imageops::overlay(&mut canvas, &sub, dx0 as i64, dy0 as i64);
    }
    canvas
}

/// Convert an RGBA8 buffer into a synchronous GPUI `RenderImage` (BGRA),
/// avoiding PNG encode/decode and async frame gaps on drag and zoom.
fn rgba_to_render_image(mut rgba: image::RgbaImage) -> Arc<gpui_kit::RenderImage> {
    for pixel in rgba.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    Arc::new(gpui_kit::RenderImage::new([image::Frame::new(rgba)]))
}

/// The crop preview as its own view entity: drags re-render only
/// this subtree. The preview image is the actual cropped square
/// (regenerated synchronously as a RenderImage on every move), shown
/// inside a circular clip, so what you frame matches the saved avatar.
struct CropView {
    source: image::DynamicImage,
    preview: Arc<gpui_kit::RenderImage>,
    dims: (u32, u32),
    offset: (f32, f32),
    zoom: f32,
    drag: Option<(f32, f32, f32, f32)>,
    /// Source resized to display size at the current zoom,
    /// cached across drag moves (rebuilt only when zoom changes
    /// the display size). Drag rebuilds then only crop + upload
    /// the 360px preview without resampling the source or PNG encoding.
    display_cache: Option<((u32, u32), image::DynamicImage)>,
}

impl CropView {
    fn new(source: image::DynamicImage) -> Self {
        let dims = (source.width(), source.height());
        let (dw, dh, _) = crop_display_dims(dims.0, dims.1, 1.0);
        let offset = ((CROP_BOX - dw) / 2.0, (CROP_BOX - dh) / 2.0);
        let key = (
            (dw.round() as u32).max(1),
            (dh.round() as u32).max(1),
        );
        let resized = source.resize_exact(
            key.0,
            key.1,
            image::imageops::FilterType::Triangle,
        );
        let preview = rgba_to_render_image(crop_preview_rgba(
            &resized,
            dims.0,
            dims.1,
            1.0,
            offset,
            CROP_BOX as u32,
        ));
        Self {
            source,
            preview,
            dims,
            offset,
            zoom: 1.0,
            drag: None,
            display_cache: Some((key, resized)),
        }
    }

    fn rebuild_preview(&mut self, cx: &mut Context<Self>) {
        let (dw, dh, _) = crop_display_dims(self.dims.0, self.dims.1, self.zoom);
        let key = (
            (dw.round() as u32).max(1),
            (dh.round() as u32).max(1),
        );
        let cache_hit = self
            .display_cache
            .as_ref()
            .is_some_and(|(k, _)| *k == key);
        if !cache_hit {
            let img = self.source.resize_exact(
                key.0,
                key.1,
                image::imageops::FilterType::Triangle,
            );
            self.display_cache = Some((key, img));
        }
        let (_, resized) = self.display_cache.as_ref().expect("populated above");
        let rgba = crop_preview_rgba(
            resized,
            self.dims.0,
            self.dims.1,
            self.zoom,
            self.offset,
            CROP_BOX as u32,
        );
        let old = std::mem::replace(&mut self.preview, rgba_to_render_image(rgba));
        cx.drop_image(old, None);
    }

    fn drag_move(&mut self, x: f32, y: f32, pressed: bool, cx: &mut Context<Self>) {
        // A move with no button pressed means the press ended
        // outside the window (no mouse-up reached us): end the
        // stale drag instead of following the hover.
        if !pressed {
            if self.drag.take().is_some() {
                cx.notify();
            }
            return;
        }
        if let Some((sx, sy, ox, oy)) = self.drag {
            let off = drag_offset(self.dims, self.zoom, (sx, sy), (ox, oy), (x, y));
            // Skip the preview rebuild when the clamp held the offset:
            // mouse-move fires far more often than the image moves.
            if off != self.offset {
                self.offset = off;
                self.rebuild_preview(cx);
                cx.notify();
            }
        }
    }

    /// Zoom around the preview centre, keeping the image point at
    /// the centre fixed.
    fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        let (zoom, offset) = zoomed_offset(self.dims, self.zoom, self.offset, factor);
        if zoom == self.zoom && offset == self.offset {
            return;
        }
        self.zoom = zoom;
        self.offset = offset;
        self.rebuild_preview(cx);
        cx.notify();
    }
}

impl Render for CropView {
    fn render(
        &mut self,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id("crop-box")
            .relative()
            .size(px(CROP_BOX))
            .rounded_full()
            .overflow_hidden()
            .border_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
            .cursor(if self.drag.is_some() {
                gpui::CursorStyle::ClosedHand
            } else {
                gpui::CursorStyle::OpenHand
            })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| {
                    if event.click_count == 2 {
                        // Double-click: reset to cover-fit, centred.
                        this.zoom = 1.0;
                        let (dw, dh, _) =
                            crop_display_dims(this.dims.0, this.dims.1, 1.0);
                        this.offset = ((CROP_BOX - dw) / 2.0, (CROP_BOX - dh) / 2.0);
                        this.drag = None;
                        this.rebuild_preview(cx);
                        cx.notify();
                        return;
                    }
                    this.drag = Some((
                        f32::from(event.position.x),
                        f32::from(event.position.y),
                        this.offset.0,
                        this.offset.1,
                    ));
                    cx.notify();
                }),
            )
            .on_scroll(cx.listener(|this, event: &ScrollEvent, _, cx| {
                // Pixel deltas (trackpads) scale proportionally so
                // a gesture eases through zooms instead of jumping
                // 10% per event to the clamp; line deltas (wheels)
                // keep the fixed step. Direction unchanged: up
                // zooms out, down zooms in.
                let factor = match event.delta {
                    ScrollDelta::Pixels(p) => {
                        (1.0 - f32::from(p.y) * 0.0012).clamp(0.92, 1.08)
                    }
                    ScrollDelta::Lines(p) => {
                        if f32::from(p.y) > 0.0 {
                            0.9
                        } else {
                            1.1
                        }
                    }
                };
                this.zoom_by(factor, cx);
                cx.stop_propagation();
            }))
            .on_pinch(cx.listener(|this, event: &PinchEvent, _, cx| {
                this.zoom_by(1.0 + event.delta, cx);
                cx.stop_propagation();
            }))
            .child(
                img(self.preview.clone())
                    .size_full()
                    .aspect_square()
                    .rounded_full()
                    .object_fit(ObjectFit::Cover),
            )
    }
}

impl AppView {
    fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let meetings = store::open()
            .and_then(|conn| store::list_meetings(&conn))
            .unwrap_or_default();
        let search = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Search meetings…")
        });
        let search_sub = cx.subscribe(&search, |this: &mut Self, _, event: &InputEvent, cx| {
            // InputEvent variants are unit here; re-reading the value
            // on every event keeps the store filter in step with typing.
            let _ = event;
            this.search_query = this.search.read(cx).value().to_string();
            this.page = 0;
            this.reload_meetings();
            cx.notify();
        });
        let tag_input = cx.new(|cx| InputState::new(window, cx).placeholder("New tag…"));
        let settings_tag_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("New tag…"));
        let other_name_input = cx
            .new(|cx| InputState::new(window, cx).placeholder("Name for this speaker…"));
        let other_name_sub = cx.subscribe(&other_name_input, |_this, _, _: &InputEvent, cx| {
            cx.notify();
        });
        // Notify on every event so the composer's focus border and
        // live preview pill re-render while typing or focusing.
        let settings_tag_sub = cx.subscribe(&settings_tag_input, |_this, _, _: &InputEvent, cx| {
            cx.notify();
        });
        let (profile_name_saved, profile_image_saved, profile_preset_saved) =
            store::open()
                .map(|conn| {
                    (
                        store::get_setting(&conn, "profile_name").unwrap_or_default(),
                        store::get_setting(&conn, "profile_image")
                            .map(std::path::PathBuf::from),
                        store::get_setting(&conn, "profile_preset"),
                    )
                })
                .unwrap_or_default();
        let hero_style_saved = store::open()
            .ok()
            .and_then(|conn| store::get_setting(&conn, "hero_wave_style"))
            .unwrap_or_default();
        let auto_detect_saved = store::open()
            .map(|conn| store::auto_detect_enabled(&conn))
            .unwrap_or_else(|_| load_auto_detect_mirror());
        // Self-heal the watcher mirror from the DB value so an OFF
        // setting can never be lost to a missing mirror file (which
        // the watcher would otherwise read as ON).
        save_auto_detect(auto_detect_saved);
        let profile_name_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Your name…"));
        let profile_name_sub = cx.subscribe(&profile_name_input, |this, _, event, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.commit_profile_name(cx);
            }
            // Focus/blur/typing all re-render so the field border
            // follows the real focus state.
            cx.notify();
        });
        let rename_input = cx.new(|cx| InputState::new(window, cx));
        let rename_sub = cx.subscribe(&rename_input, |this, _, event: &InputEvent, cx| {
            // Only Enter commits here. Blur deliberately does
            // nothing: clicking away must neither save nor revert;
            // the tick and cross buttons (or Escape) decide.
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.commit_rename(cx);
            }
        });
        let mut view = Self {
            recording: false,
            paused: false,
            view: View::Home,
            meetings,
            tags_list: Vec::new(),
            tag_filter: None,
            sort: store::MeetingSort::Newest,
            search_query: String::new(),
            speaker_counts: std::collections::HashMap::new(),
            stats_total: 0,
            stats_total_secs: 0,
            stats_this_week: 0,
            stats_words: 0,
            hero_style: HeroWaveStyle::parse(&hero_style_saved),
            page: 0,
            sort_menu: None,
            hovered_delete: None,
            hovered_export: None,
            selected_ids: Vec::new(),
            group_tag_open: false,
            settings_open: false,
            expanded_tags_for: None,
            tag_popover_creating: false,
            popover_tag_color: "zinc".to_string(),
            popover_tag_icon: "tag".to_string(),
            showing_live: false,
            status_msg: None,
            status_seen: None,
            toast: None,
            capture: None,
            rx: None,
            worker_tx: None,
            result_rx: None,
            jobs_sent: 0,
            results_received: 0,
            streaming: false,
            segments: Vec::new(),
            resume_offset_secs: 0.0,
            selected: None,
            current_meeting: None,
            started_at: None,
            note: String::new(),
            scroll: ScrollHandle::new(),
            list_scroll: ScrollHandle::new(),
            search,
            search_sub,
            editing: None,
            rename_input,
            rename_sub,
            devices: audio::device_names(),
            mic_sources: audio::list_mic_sources(),
            mic_default: audio::default_source_target(),
            selected_mic: load_selected_mic(),
            sys_sources: audio::list_system_sources(),
            sys_default: audio::default_system_target(),
            selected_sys: load_selected_sys(),
            audio_dropdown: None,
            audio_refreshing: None,
            audio_refresh_result: Arc::new(std::sync::Mutex::new(None)),
            audio_refresh_gen: 0,
            meter_capture: None,
            meter_rx: None,
            meter_failed: false,
            tag_input,
            settings_tag_input,
            selected_segment: None,
            seg_formats: std::collections::HashMap::new(),
            seg_text_layouts: Rc::new(std::cell::RefCell::new(
                std::collections::HashMap::new(),
            )),
            seg_text_bounds: Rc::new(std::cell::RefCell::new(
                std::collections::HashMap::new(),
            )),
            seg_row_bounds: Rc::new(std::cell::RefCell::new(
                std::collections::HashMap::new(),
            )),
            drag_sel: None,
            sel_range: None,
            seg_click_suppress: false,
            speaker_names: std::collections::HashMap::new(),
            speaker_avatars: std::collections::HashMap::new(),
            other_name_input,
            _other_name_sub: other_name_sub,
            editing_speaker: None,
            speaker_edit_avatar: None,
            _settings_tag_sub: settings_tag_sub,
            new_tag_color: "zinc".to_string(),
            new_tag_icon: "tag".to_string(),
            tag_modal_open: false,
            tag_editing: None,
            confirm: None,
            settings_tab: 0,
            profile_name: profile_name_saved.clone(),
            profile_image: profile_image_saved
                .as_ref()
                .and_then(|p| Self::load_avatar_image(p)),
            profile_preset: profile_preset_saved,
            profile_image_draft: None,
            profile_image_draft_src: None,
            profile_preset_draft: None,
            profile_image_draft_bytes: None,
            crop_open: false,
            crop_bytes: None,
            crop_view: None,
            crop_panel_press: false,
            modal_input_press: false,
            profile_name_input,
            _profile_name_sub: profile_name_sub,
            settings_scroll: ScrollHandle::new(),
            shortcut: load_shortcut(),
            auto_detect_meetings: auto_detect_saved,
            shortcut_capturing: None,
            shortcut_focus: cx.focus_handle(),
            root_focus: cx.focus_handle(),
            _ticks: None,
            auto_task: None,
            _poll: None,
            _idle_trim: None,
            capsule_stop_requested: Arc::new(AtomicBool::new(false)),
            capsule_pause_intent: Arc::new(std::sync::Mutex::new(None)),
            capsule_paused: Arc::new(AtomicBool::new(false)),
            paused_total_ms: Arc::new(AtomicU64::new(0)),
            pause_started_ms: Arc::new(AtomicU64::new(0)),
            bufs: std::collections::HashMap::new(),
            capsule_writer_stop: Arc::new(AtomicBool::new(false)),
            capsule_writer: None,
            update_state: updater::UpdateState::Idle,
            _update_task: None,
        };
        if !profile_name_saved.is_empty() {
            view.profile_name_input.update(cx, |state, cx| {
                state.set_value(profile_name_saved.clone(), window, cx)
            });
        }
        view.reload_meetings();
        if AUTO_START.load(Ordering::Relaxed) {
            view.auto_task = Some(cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .timer(Duration::from_millis(800))
                    .await;
                this.update(cx, |state, cx| {
                    if !state.recording {
                        state.toggle_recording(cx);
                    }
                })
                .ok();
            }));
        }
        // Heap trim once startup transients settle, so freed
        // font-scan/shader/image buffers return to the OS instead
        // of sitting in allocator free lists at idle. Also reclaim
        // clean file-backed pages faulted in during GPU driver
        // enumeration (see `reclaim_file_pages`): first pass at
        // 3 s, then every 60 s so pages faulted in by transient
        // screens (settings, profile) are released again at idle.
        view._idle_trim = Some(cx.spawn(async move |_this, cx| {
            let mut delay = Duration::from_secs(3);
            loop {
                cx.background_executor().timer(delay).await;
                trim_malloc();
                reclaim_file_pages();
                delay = Duration::from_secs(60);
            }
        }));
        view._update_task = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_secs(4)).await;
            let res = cx
                .background_executor()
                .spawn(async move { updater::check_latest_release() })
                .await;
            let _ = this.update(cx, |this, cx| {
                match res {
                    Ok(Some(asset)) => {
                        this.update_state = updater::UpdateState::Available(asset);
                    }
                    Ok(None) => {
                        this.update_state = updater::UpdateState::UpToDate;
                    }
                    Err(_) => {
                        this.update_state = updater::UpdateState::Idle;
                    }
                }
                cx.notify();
            });
        }));
        // Always-on intent poll: shortcut and watcher launches signal this
        // running copy through tiny files in the data dir.
        let audio_refresh_result = view.audio_refresh_result.clone();
        view._poll = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(200))
                    .await;
                let toggle = toggle_path().exists();
                let start = start_path().exists();
                if toggle {
                    let _ = std::fs::remove_file(toggle_path());
                }
                if start {
                    let _ = std::fs::remove_file(start_path());
                }
                this.update(cx, |state, cx| {
                    // Audio source refresh finished on the background
                    // thread: swap in the new lists and re-animate rows.
                    if let Ok(mut slot) = audio_refresh_result.lock() {
                        if let Some(result) = slot.take() {
                            match result {
                                AudioRefreshResult::Mic(sources, default) => {
                                    state.mic_sources = sources;
                                    state.mic_default = default;
                                    if let Some(sel) = &state.selected_mic {
                                        if !state.mic_sources.iter().any(|m| &m.serial == sel) {
                                            state.selected_mic = None;
                                            save_selected_mic(&None);
                                        }
                                    }
                                }
                                AudioRefreshResult::Sys(sources, default) => {
                                    state.sys_sources = sources;
                                    state.sys_default = default;
                                    if let Some(sel) = &state.selected_sys {
                                        if !state.sys_sources.iter().any(|m| &m.serial == sel) {
                                            state.selected_sys = None;
                                            save_selected_sys(&None);
                                        }
                                    }
                                }
                            }
                            state.audio_refreshing = None;
                            state.audio_refresh_gen += 1;
                            state.devices = audio::device_names();
                            cx.notify();
                        }
                    }
                    // Status lines expire after a few seconds instead
                    // of following the user onto every page. Each
                    // message is timed from when the poll first sees
                    // it, so existing assignment sites need no changes.
                    if let Some(msg) = state.status_msg.clone() {
                        let mut action = 1u8;
                        if let Some((seen, since)) = &state.status_seen {
                            if *seen == msg {
                                action = if since.elapsed() >= Duration::from_secs(6) {
                                    2
                                } else {
                                    0
                                };
                            }
                        }
                        match action {
                            1 => state.status_seen = Some((msg, Instant::now())),
                            2 => {
                                state.status_msg = None;
                                state.status_seen = None;
                                cx.notify();
                            }
                            _ => {}
                        }
                    } else {
                        state.status_seen = None;
                    }
                    // Toasts expire after 4 seconds.
                    let toast_expired = matches!(
                        &state.toast,
                        Some((_, _, since)) if since.elapsed() >= Duration::from_secs(4)
                    );
                    if toast_expired {
                        state.toast = None;
                        cx.notify();
                    }
                    // Live level preview while the Audio settings
                    // page is open: a throwaway capture feeds the
                    // meters so they move before any meeting starts.
                    // Dropped when the page closes, another tab opens,
                    // or a real capture (meeting) starts.
                    let wants_meter = state.settings_open
                        && state.settings_tab == 1
                        && !state.recording;
                    if wants_meter {
                        if state.meter_capture.is_none() && !state.meter_failed {
                            match audio::LiveCapture::start(
                                state.selected_mic.as_deref(),
                                state.selected_sys.as_deref(),
                                false,
                            ) {
                                Ok((cap, rx, _frames)) => {
                                    state.meter_capture = Some(cap);
                                    state.meter_rx = Some(rx);
                                }
                                Err(_) => state.meter_failed = true,
                            }
                        }
                        if let Some(rx) = &state.meter_rx {
                            while rx.try_recv().is_ok() {}
                        }
                        cx.notify();
                    } else {
                        state.meter_capture = None;
                        state.meter_rx = None;
                        state.meter_failed = false;
                        if state.settings_tab != 1 || !state.settings_open {
                            state.audio_dropdown = None;
                        }
                    }
                    if toggle {
                        state.toggle_recording(cx);
                    } else if start && !state.recording {
                        state.toggle_recording(cx);
                    }
                })
                .ok();
            }
        }));
        view
    }

    /// Reload the filtered meeting list, tags, speaker counts, and
    /// library stats from the store. Uses the cached search text, so
    /// callers without a `cx` (Stop path) can use it too.
    fn reload_meetings(&mut self) {
        let Ok(conn) = store::open() else { return };
        if let Ok(list) = store::list_meetings_filtered(
            &conn,
            &self.search_query,
            self.tag_filter,
            self.sort,
        ) {
            self.meetings = list;
        }
        if let Ok(tags) = store::list_tags(&conn) {
            self.tags_list = tags;
        }
        // Distinct-speaker counts for the visible rows, one query.
        self.speaker_counts.clear();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT meeting_id, COUNT(DISTINCT speaker) FROM segments GROUP BY meeting_id",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            }) {
                for row in rows.flatten() {
                    self.speaker_counts.insert(row.0, row.1.max(0) as usize);
                }
            }
        }
        // Unfiltered library stats for the home hero chips.
        if let Ok((total, secs)) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(duration_secs), 0) FROM meetings",
            [],
            |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)),
        ) {
            self.stats_total = total;
            self.stats_total_secs = secs;
        }
        let week_ago = (chrono::Local::now() - chrono::Duration::days(7))
            .format("%Y-%m-%dT%H:%M:%S")
            .to_string();
        if let Ok(n) = conn.query_row(
            "SELECT COUNT(*) FROM meetings WHERE started_at >= ?1",
            rusqlite::params![week_ago],
            |r| r.get::<_, i64>(0),
        ) {
            self.stats_this_week = n;
        }
        // Total spoken words across the library (hero sentence).
        // Counting in Rust keeps the estimate honest: it is the
        // actual stored text, not a duration-based guess.
        self.stats_words = 0;
        if let Ok(mut stmt) = conn.prepare("SELECT text FROM segments") {
            if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                let mut words = 0usize;
                for row in rows.flatten() {
                    words += row.split_whitespace().count();
                }
                self.stats_words = words;
            }
        }
        let pages = ((self.meetings.len() + 9) / 10).max(1);
        if self.page >= pages {
            self.page = pages - 1;
        }
    }

    /// Load one meeting straight from the store, for when the
    /// current Home filter excludes it (tag untoggle, rename).
    fn load_meeting(id: i64) -> Option<store::Meeting> {
        let conn = store::open().ok()?;
        let (id, title, started_at, duration_secs, segment_count) = conn
            .query_row(
                "SELECT id, title, started_at, duration_secs, \
                 (SELECT COUNT(*) FROM segments WHERE meeting_id = meetings.id) \
                 FROM meetings WHERE id = ?1",
                rusqlite::params![id],
                |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                    ))
                },
            )
            .ok()?;
        let tag_details = store::tag_details_for_meeting(&conn, id).unwrap_or_default();
        let tags = tag_details.iter().map(|t| t.name.clone()).collect();
        Some(store::Meeting {
            id,
            title,
            started_at,
            duration_secs,
            segment_count,
            tags,
            tag_details,
        })
    }

    /// Toggle one tag on one meeting, persist, and reload. The
    /// expanded assign strip stays open for further toggles.
    /// Current assignments are read from the store so this also
    /// works when the active Home filter hides the meeting.
    fn toggle_tag(&mut self, meeting_id: i64, tag_id: i64, cx: &mut Context<Self>) {
        let Ok(conn) = store::open() else { return };
        if let Ok(tags) = store::list_tags(&conn) {
            self.tags_list = tags;
        }
        let mut ids: Vec<i64> = store::tags_for_meeting(&conn, meeting_id)
            .unwrap_or_default()
            .iter()
            .filter_map(|name| {
                self.tags_list
                    .iter()
                    .find(|t| t.name.eq_ignore_ascii_case(name))
                    .map(|t| t.id)
            })
            .collect();
        if let Some(pos) = ids.iter().position(|id| *id == tag_id) {
            ids.remove(pos);
        } else {
            ids.push(tag_id);
        }
        let _ = store::set_meeting_tags(&conn, meeting_id, &ids);
        self.reload_meetings();
        cx.notify();
    }

    /// Create the tag typed in the assign strip and assign it to the
    /// expanded meeting. Blank input is a no-op.
    fn commit_new_tag(&mut self, meeting_id: i64, window: &mut Window, cx: &mut Context<Self>) {
        let name = self.tag_input.read(cx).value().trim().to_string();
        if name.is_empty() {
            return;
        }
        let Ok(conn) = store::open() else { return };
        let Ok(tag_id) = store::create_tag_with_style(
            &conn,
            &name,
            &self.popover_tag_color,
            &self.popover_tag_icon,
        ) else {
            return;
        };
        if tag_id > 0 {
            if let Ok(tags) = store::list_tags(&conn) {
                self.tags_list = tags;
            }
            let mut ids: Vec<i64> = store::tags_for_meeting(&conn, meeting_id)
                .unwrap_or_default()
                .iter()
                .filter_map(|n| {
                    self.tags_list
                        .iter()
                        .find(|t| t.name.eq_ignore_ascii_case(n))
                        .map(|t| t.id)
                })
                .collect();
            if !ids.contains(&tag_id) {
                ids.push(tag_id);
            }
            let _ = store::set_meeting_tags(&conn, meeting_id, &ids);
        }
        self.tag_input
            .update(cx, |state, cx| state.set_value(String::new(), window, cx));
        self.tag_popover_creating = false;
        self.reload_meetings();
        cx.notify();
    }

    /// Show the success toast (expires in the poll loop after 4s).
    fn show_toast(&mut self, title: impl Into<String>, body: impl Into<String>) {
        self.toast = Some((title.into(), body.into(), Instant::now()));
    }

    /// Write one meeting's Markdown export into `dir` under the
    /// `opendialogue-<slug>-<id>.md` name. Sync helper shared by the
    /// single and group picker flows.
    fn export_meeting_to(
        &self,
        id: i64,
        dir: &std::path::Path,
    ) -> Result<std::path::PathBuf, String> {
        let title = self
            .meetings
            .iter()
            .find(|m| m.id == id)
            .map(|m| m.title.clone())
            .or_else(|| Self::load_meeting(id).map(|m| m.title))
            .unwrap_or_else(|| "meeting".to_string());
        let content = store::open()
            .ok()
            .and_then(|conn| store::export_meeting_md(&conn, id))
            .ok_or_else(|| format!("meeting {id} not found."))?;
        let path = dir.join(format!("opendialogue-{}-{}.md", slugify(&title), id));
        std::fs::write(&path, content).map_err(|e| e.to_string())?;
        Ok(path)
    }

    /// Ask for a destination folder, then write the meeting's
    /// Markdown there. Cancelling the picker does nothing.
    fn export_meeting(&mut self, id: i64, cx: &mut Context<Self>) {
        // Never export a meeting that is still recording (or
        // paused mid-recording): the transcript is unfinished.
        if self.recording && self.current_meeting == Some(id) {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Export transcription".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = rx.await;
            if let Ok(Ok(Some(paths))) = picked {
                if let Some(dir) = paths.into_iter().next() {
                    this.update(cx, |state, cx| {
                        match state.export_meeting_to(id, &dir) {
                            Ok(path) => {
                                eprintln!("[export] wrote {}", path.display());
                                state.status_msg =
                                    Some(format!("Exported to {}", path.display()));
                                let body = format!("Saved to {}", path.display());
                                state.show_toast("Exported", body);
                            }
                            Err(e) => {
                                eprintln!("[export] failed: {e}");
                                state.status_msg = Some(format!("Export failed: {e}"));
                            }
                        }
                        cx.notify();
                    })
                    .ok();
                }
            }
        })
        .detach();
    }

    /// Delete a meeting outright (row trash icon). Refuses while that
    /// meeting is the one recording; reports the outcome in the status line.
    fn delete_meeting_by_id(&mut self, mid: i64, cx: &mut Context<Self>) {
        if self.recording && self.current_meeting == Some(mid) {
            self.status_msg = Some("Stop the meeting before deleting it.".to_string());
        } else if let Ok(conn) = store::open() {
            match store::delete_meeting(&conn, mid) {
                Ok(()) => {
                    self.status_msg = Some("Meeting deleted.".to_string());
                    if self.selected == Some(mid) {
                        self.selected = None;
                    }
                    self.view = View::Home;
                    self.reload_meetings();
                }
                Err(e) => {
                    self.status_msg = Some(format!("Could not delete the meeting: {e}"));
                }
            }
        }
        cx.notify();
    }

    /// Ask before deleting one meeting (row trash). The live
    /// recording meeting refuses immediately, as before.
    fn ask_delete_meeting(&mut self, mid: i64, cx: &mut Context<Self>) {
        if self.recording && self.current_meeting == Some(mid) {
            self.status_msg = Some("Stop the meeting before deleting it.".to_string());
            cx.notify();
            return;
        }
        let title = self
            .meetings
            .iter()
            .find(|m| m.id == mid)
            .map(|m| m.title.clone())
            .unwrap_or_else(|| "this meeting".to_string());
        self.confirm = Some(ConfirmState {
            kind: ConfirmKind::Meeting,
            ids: vec![mid],
            title,
        });
        cx.notify();
    }

    /// Ask before deleting the group selection.
    fn ask_group_delete(&mut self, cx: &mut Context<Self>) {
        if self.selected_ids.is_empty() {
            return;
        }
        self.confirm = Some(ConfirmState {
            kind: ConfirmKind::Meetings,
            ids: self.selected_ids.clone(),
            title: String::new(),
        });
        cx.notify();
    }

    /// Ask before deleting a tag (Settings trash).
    fn ask_delete_tag(&mut self, tid: i64, cx: &mut Context<Self>) {
        let name = self
            .tags_list
            .iter()
            .find(|t| t.id == tid)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| "this tag".to_string());
        self.confirm = Some(ConfirmState {
            kind: ConfirmKind::Tag,
            ids: vec![tid],
            title: name,
        });
        cx.notify();
    }

    /// Dismiss the confirmation modal without deleting.
    fn cancel_confirm(&mut self, cx: &mut Context<Self>) {
        self.confirm = None;
        cx.notify();
    }

    /// Run the confirmed deletion.
    fn apply_confirm_delete(&mut self, cx: &mut Context<Self>) {
        let Some(state) = self.confirm.take() else {
            return;
        };
        match state.kind {
            ConfirmKind::Tag => {
                let tid = state.ids[0];
                if let Ok(conn) = store::open() {
                    let _ = store::delete_tag(&conn, tid);
                }
                if self.tag_filter == Some(tid) {
                    self.tag_filter = None;
                }
                self.status_msg = Some("Tag deleted.".to_string());
                self.reload_meetings();
                cx.notify();
            }
            ConfirmKind::Meeting => self.delete_meeting_by_id(state.ids[0], cx),
            ConfirmKind::Meetings => self.group_delete(cx),
        }
    }

    /// Toggle one meeting in the group selection (row checkbox).
    fn toggle_select(&mut self, mid: i64, cx: &mut Context<Self>) {
        if let Some(pos) = self.selected_ids.iter().position(|&id| id == mid) {
            self.selected_ids.remove(pos);
        } else {
            self.selected_ids.push(mid);
        }
        if self.selected_ids.is_empty() {
            self.group_tag_open = false;
        }
        cx.notify();
    }

    /// Export every selected meeting as Markdown into one chosen
    /// folder (a single picker prompt for the whole group).
    /// Cancelling the picker does nothing.
    fn group_download(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_ids.clone();
        if ids.is_empty() {
            return;
        }
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Export transcription".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = rx.await;
            if let Ok(Ok(Some(paths))) = picked {
                if let Some(dir) = paths.into_iter().next() {
                    this.update(cx, |state, cx| {
                        let mut exported = 0usize;
                        let mut skipped_live = false;
                        let mut last_err: Option<String> = None;
                        for mid in &ids {
                            // The meeting still recording is not
                            // exportable yet; skip it like delete does.
                            if state.recording && state.current_meeting == Some(*mid) {
                                skipped_live = true;
                                continue;
                            }
                            match state.export_meeting_to(*mid, &dir) {
                                Ok(path) => {
                                    eprintln!("[export] wrote {}", path.display());
                                    exported += 1;
                                }
                                Err(e) => {
                                    eprintln!("[export] meeting {mid} failed: {e}");
                                    last_err = Some(e);
                                }
                            }
                        }
                        if exported > 0 {
                            state.status_msg = Some(format!(
                                "Exported {} meetings as Markdown to {}.",
                                exported,
                                dir.display()
                            ));
                            let title = format!("Exported {exported} meetings");
                            state.show_toast(title, dir.display().to_string());
                            if let Some(e) = &last_err {
                                state.status_msg = Some(format!("Export failed: {e}"));
                            }
                        } else if let Some(e) = last_err {
                            state.status_msg = Some(format!("Export failed: {e}"));
                        }
                        if skipped_live {
                            let note =
                                "The meeting still recording was skipped; stop it before exporting.";
                            state.status_msg = Some(match state.status_msg.take() {
                                Some(s) => format!("{s} {note}"),
                                None => note.to_string(),
                            });
                        }
                        cx.notify();
                    })
                    .ok();
                }
            }
        })
        .detach();
    }

    /// Delete every selected meeting. The live recording meeting, if
    /// selected, is skipped and reported.
    fn group_delete(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_ids.clone();
        let mut deleted = 0usize;
        let mut skipped_live = false;
        if let Ok(conn) = store::open() {
            for mid in &ids {
                if self.recording && self.current_meeting == Some(*mid) {
                    skipped_live = true;
                    continue;
                }
                if store::delete_meeting(&conn, *mid).is_ok() {
                    deleted += 1;
                }
            }
        }
        if self.selected.map(|s| ids.contains(&s)).unwrap_or(false) {
            self.selected = None;
        }
        self.selected_ids.clear();
        self.group_tag_open = false;
        self.view = View::Home;
        self.status_msg = Some(if skipped_live {
            format!(
                "Deleted {deleted} meetings. Stop the recording to delete the live one."
            )
        } else {
            format!("Deleted {deleted} meetings.")
        });
        self.reload_meetings();
        cx.notify();
    }

    /// Assign one tag to every selected meeting, keeping each
    /// meeting's existing tags.
    fn assign_tag_to_selected(&mut self, tag_id: i64, cx: &mut Context<Self>) {
        let name = self
            .tags_list
            .iter()
            .find(|t| t.id == tag_id)
            .map(|t| t.name.clone())
            .unwrap_or_default();
        let ids = self.selected_ids.clone();
        if let Ok(conn) = store::open() {
            for mid in &ids {
                let _ = store::add_meeting_tag(&conn, *mid, tag_id);
            }
        }
        self.group_tag_open = false;
        self.status_msg = Some(format!("Tag “{name}” assigned to {} meetings.", ids.len()));
        self.reload_meetings();
        cx.notify();
    }

    /// Engines now load on the transcription worker thread; this only
    /// keeps the friendly missing-model error at meeting start.
    fn ensure_engine(&self) -> Result<(), String> {
        if !transcribe::model_path().exists() && !transcribe::parakeet_dir().exists() {
            return Err(format!(
                "speech model missing. Expected Parakeet at {} or Whisper at {}.",
                transcribe::parakeet_dir().display(),
                transcribe::model_path().display()
            ));
        }
        Ok(())
    }

    /// Spawn the per-meeting transcription worker (fresh engines,
    /// fresh diarizer state, fresh echo history). With a frame
    /// receiver, runs the unified streaming worker instead of batch.
    fn spawn_worker(
        &mut self,
        frame_rx: Option<std::sync::mpsc::Receiver<audio::FrameEvent>>,
        meeting_id: Option<i64>,
    ) {
        let (result_tx, result_rx) = std::sync::mpsc::channel::<TranscribeResult>();
        if let Some(frx) = frame_rx {
            let resume = self.resume_offset_secs;
            std::thread::spawn(move || {
                worker_loop_streaming(frx, result_tx, meeting_id, resume)
            });
            self.worker_tx = None;
        } else {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<TranscribeJob>();
            std::thread::spawn(move || worker_loop(job_rx, result_tx));
            self.worker_tx = Some(job_tx);
        }
        self.result_rx = Some(result_rx);
        self.jobs_sent = 0;
        self.results_received = 0;
    }

    fn start_meeting(&mut self) -> Result<(), String> {
        self.ensure_engine()?;
        // Every explicit start is a new meeting.
        self.resume_offset_secs = 0.0;
        let conn = store::open().map_err(|e| e.to_string())?;
        let now = chrono::Local::now();
        let title = format!("Meeting {}", now.format("%b %d %I:%M %p"));
        let started = now.format("%Y-%m-%dT%H:%M:%S").to_string();
        let id = store::create_meeting(&conn, &title, &started).map_err(|e| e.to_string())?;
        self.meetings.insert(
            0,
            store::Meeting {
                id,
                title,
                started_at: started,
                duration_secs: 0,
                segment_count: 0,
                tags: Vec::new(),
                tag_details: Vec::new(),
            },
        );
        self.refresh_mic_sources();
        self.refresh_sys_sources();
        let mic_target = self.selected_mic.clone();
        let sys_target = self.selected_sys.clone();
        let streaming = transcribe::unified_present();
        let (capture, rx, frame_rx) =
            audio::LiveCapture::start(mic_target.as_deref(), sys_target.as_deref(), streaming)
                .map_err(|e| {
                format!("could not start audio capture ({e}). Is PipeWire running?")
            })?;
        self.streaming = streaming;
        self.current_meeting = Some(id);
        self.selected = Some(id);
        self.showing_live = true;
        self.view = View::Transcript(id);
        self.load_speaker_customs(id);
        self.load_seg_formats();
        self.capture = Some(capture);
        self.rx = if streaming { None } else { Some(rx) };
        self.paused = false;
        self.capsule_paused.store(false, Ordering::Relaxed);
        self.paused_total_ms.store(0, Ordering::Relaxed);
        self.pause_started_ms.store(0, Ordering::Relaxed);
        self.bufs.clear();
        self.spawn_worker(frame_rx, Some(id));
        self.segments.clear();
        if self.resume_offset_secs > 0.0 {
            if let Ok(conn) = store::open() {
                if let Ok(rows) = store::list_segments(&conn, id) {
                    self.segments = rows
                        .into_iter()
                        .map(|r| ShownSeg {
                            id: r.id,
                            speaker: r.speaker,
                            start_secs: r.start_secs,
                            text: r.text,
                        })
                        .collect();
                }
            }
        }
        self.started_at = Some(Instant::now());
        self.note.clear();
        Ok(())
    }

    /// Hand one merged chunk to the transcription worker. Never
    /// transcribes inline, so the UI thread stays responsive.
    fn flush_speaker(&mut self, speaker: &'static str) {
        let Some(buf) = self.bufs.remove(speaker) else {
            return;
        };
        if buf.samples.is_empty() {
            return;
        }
        let job = TranscribeJob {
            speaker,
            samples: buf.samples,
            first_start: buf.first_start,
            meeting_id: self.current_meeting,
            resume_offset_secs: self.resume_offset_secs,
        };
        match &self.worker_tx {
            Some(tx) => {
                if tx.send(job).is_ok() {
                    self.jobs_sent += 1;
                } else {
                    eprintln!("[transcribe] worker channel closed; {speaker} chunk dropped");
                }
            }
            None => eprintln!("[transcribe] no worker for {speaker} chunk; dropped"),
        }
    }

    fn apply_result(&mut self, result: TranscribeResult) {
        self.results_received += 1;
        // When a stored meeting is open during recording, results for
        // the live meeting must not append into its transcript.
        if !self.showing_live {
            let delta = result.rows.iter().filter(|r| r.id >= 0).count() as i64
                - result.remove_ids.len() as i64;
            if delta != 0 {
                if let Some(id) = self.current_meeting {
                    if let Some(m) = self.meetings.iter_mut().find(|m| m.id == id) {
                        m.segment_count = (m.segment_count + delta).max(0);
                    }
                }
            }
            return;
        }
        let mut delta: i64 = 0;
        if !result.remove_ids.is_empty() {
            let removed_real = self
                .segments
                .iter()
                .filter(|s| s.id > 0 && result.remove_ids.contains(&s.id))
                .count() as i64;
            self.segments
                .retain(|s| !result.remove_ids.contains(&s.id));
            delta -= removed_real;
        }
        for row in result.rows {
            if row.id < 0 {
                // Tentative streaming row: upsert in place, never counted.
                if let Some(pos) = self.segments.iter().position(|s| s.id == row.id) {
                    self.segments[pos] = row;
                } else {
                    self.segments.push(row);
                }
            } else {
                self.segments.push(row);
                delta += 1;
            }
        }
        if delta != 0 {
            if let Some(id) = self.current_meeting {
                if let Some(m) = self.meetings.iter_mut().find(|m| m.id == id) {
                    m.segment_count += delta;
                }
            }
        }
    }

    /// Apply any finished worker results without blocking.
    fn poll_results(&mut self) {
        let Some(rx) = &self.result_rx else {
            return;
        };
        let mut ready = Vec::new();
        while let Ok(r) = rx.try_recv() {
            ready.push(r);
        }
        for r in ready {
            self.apply_result(r);
        }
    }

    /// Block until every queued job has a result (used only at Stop,
    /// so the tail chunk is transcribed before the meeting finishes).
    /// Bounded: gives up after 120 s or if the worker channel closes.
    fn wait_results(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while self.results_received < self.jobs_sent {
            let got = {
                let Some(rx) = &self.result_rx else {
                    return;
                };
                rx.recv_timeout(Duration::from_millis(200))
            };
            match got {
                Ok(r) => self.apply_result(r),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if Instant::now() >= deadline {
                        eprintln!(
                            "[transcribe] stop wait timed out after 120s ({} of {} results)",
                            self.results_received, self.jobs_sent
                        );
                        return;
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    eprintln!("[transcribe] worker exited with jobs outstanding; continuing stop");
                    return;
                }
            }
        }
    }

    // (Transcription itself lives in worker_loop below; the UI thread
    // only enqueues chunks and applies results.)
    // (KEEP_WAV retention and diarizer labeling moved to the worker.)
    // (Echo dedupe, DB writes, and UI rows are produced by the worker
    // and applied via apply_result.)

    /// Transcribe every finished utterance waiting in the channel.
    /// In streaming mode there are no utterances; just apply results.
    fn drain_utterances(&mut self) {
        if self.streaming {
            self.poll_results();
            return;
        }
        let mut pending: Vec<audio::Utterance> = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(u) = rx.try_recv() {
                pending.push(u);
            }
        }
        // Only stick to the bottom when the reader is already there.
        // GPUI stores max_offset positive; offset reaches -max at the bottom
        // (scroll_to_bottom lands exactly on -max, so a tight threshold is
        // safe and lets small wheel-up nudges leave the bottom for good).
        let at_bottom = {
            let d = f32::from(self.scroll.offset().y + self.scroll.max_offset().y);
            d.abs() < 8.0
        };
        if std::env::var_os("NM_DEBUG_SCROLL").is_some() {
            eprintln!(
                "[scroll] offset={:?} max={:?} bounds={:?} at_bottom={at_bottom} lines={}",
                self.scroll.offset(),
                self.scroll.max_offset(),
                self.scroll.bounds(),
                self.segments.len()
            );
        }
        for u in pending {
            // Merge rapid same-speaker fragments into one chunk before
            // transcription. Models fail on isolated 1-2 word pieces; a
            // chunk of connected phrases gives sentence context. A chunk
            // flushes when the speaker pauses >= 2 s, at ~8 s of audio,
            // or after 12 s of speech (smaller caps = sooner first text).
            let flush_first = match self.bufs.get(u.speaker) {
                Some(b) => {
                    u.start_secs - b.last_end >= 2.0
                        || b.samples.len() >= 128_000
                        || u.start_secs - b.first_start >= 12.0
                }
                None => false,
            };
            if flush_first {
                self.flush_speaker(u.speaker);
            }
            let buf = self
                .bufs
                .entry(u.speaker)
                .or_insert_with(|| PendingChunk {
                    samples: Vec::new(),
                    first_start: u.start_secs,
                    last_end: u.start_secs,
                    last_arrival: Instant::now(),
                });
            buf.samples.extend_from_slice(&u.samples);
            buf.last_end = u.start_secs + u.samples.len() as f64 / 16000.0;
            buf.last_arrival = Instant::now();
            // (Transcription happens in flush_speaker once the merged
            // chunk is complete.)
        }
        // VAD already waits out its hangover before emitting a
        // fragment, and a following fragment cannot be emitted until
        // its own hangover expires, so a short coalesce window is
        // enough (the stream-gap rule above does the real merging).
        let idle: Vec<&'static str> = self
            .bufs
            .iter()
            .filter(|(_, b)| b.last_arrival.elapsed() >= Duration::from_millis(400))
            .map(|(s, _)| *s)
            .collect();
        for s in idle {
            self.flush_speaker(s);
        }
        self.poll_results();
        if at_bottom {
            self.scroll.scroll_to_bottom();
        }
    }

    /// Streaming stop: apply results until the worker exits and its
    /// result channel disconnects (bounded at 120 s).
    fn wait_streaming_done(&mut self) {
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let got = {
                let Some(rx) = &self.result_rx else {
                    return;
                };
                rx.recv_timeout(Duration::from_millis(200))
            };
            match got {
                Ok(r) => self.apply_result(r),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if Instant::now() >= deadline {
                        eprintln!("[unified] stop wait timed out after 120s");
                        return;
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    fn stop_meeting(&mut self) {
        if let Some(cap) = self.capture.take() {
            let paused_ms = self.paused_total_ms.load(Ordering::Relaxed)
                + {
                    let ps = self.pause_started_ms.load(Ordering::Relaxed);
                    if ps > 0 {
                        now_millis().saturating_sub(ps)
                    } else {
                        0
                    }
                };
            let secs = (cap.stop() * 1000 + (self.resume_offset_secs * 1000.0) as u64)
                .saturating_sub(paused_ms)
                / 1000;
            self.capsule_writer_stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.capsule_writer.take() {
                let _ = h.join();
            }
            write_capsule_state(false, 0.0, 0.0, secs, false);
            // Drop any capsule intent that arrived during teardown
            // so it cannot leak into the next meeting.
            let _ = std::fs::remove_file(capsule_stop_path());
            let _ = std::fs::remove_file(capsule_pause_path());
            self.capsule_stop_requested.store(false, Ordering::Relaxed);
            if let Ok(mut slot) = self.capsule_pause_intent.lock() {
                *slot = None;
            }
            self.drain_utterances();
            let pending_speakers: Vec<&'static str> = self.bufs.keys().copied().collect();
            for s in pending_speakers {
                self.flush_speaker(s);
            }
            // Wait (bounded) for the worker to transcribe the tail
            // chunks before finishing the meeting, then retire it.
            // Streaming: capture stop closes the frame channel, so
            // wait until the worker commits and exits (disconnect).
            if self.streaming {
                self.wait_streaming_done();
            } else {
                self.wait_results();
            }
            self.streaming = false;
            self.worker_tx = None;
            self.result_rx = None;
            if let Some(id) = self.current_meeting.take() {
                if let Ok(conn) = store::open() {
                    store::finish_meeting(&conn, id, secs as i64).ok();
                }
            }
            self.resume_offset_secs = 0.0;
            self.reload_meetings();
        }
        self.rx = None;
        self.started_at = None;
        self.paused = false;
        self.capsule_paused.store(false, Ordering::Relaxed);
        self.paused_total_ms.store(0, Ordering::Relaxed);
        self.pause_started_ms.store(0, Ordering::Relaxed);
    }

    /// Elapsed meeting time excluding paused time. Every visible timer
    /// (header chip, duration line, capsule) must use this, not wall clock.
    fn display_elapsed(&self) -> Duration {
        let Some(started) = self.started_at else {
            return Duration::ZERO;
        };
        let mut paused_ms = self.paused_total_ms.load(Ordering::Relaxed);
        let ps = self.pause_started_ms.load(Ordering::Relaxed);
        if ps > 0 {
            paused_ms += now_millis().saturating_sub(ps);
        }
        let wall_ms =
            started.elapsed().as_millis() as u64 + (self.resume_offset_secs * 1000.0) as u64;
        Duration::from_millis(wall_ms.saturating_sub(paused_ms))
    }

    fn toggle_pause(&mut self) {
        if !self.recording || self.capture.is_none() {
            eprintln!(
                "[capsule] toggle_pause discarded (recording={} capture={})",
                self.recording,
                self.capture.is_some()
            );
            return;
        }
        self.paused = !self.paused;
        eprintln!("[capsule] paused={}", self.paused);
        if self.paused {
            self.pause_started_ms.store(now_millis(), Ordering::Relaxed);
        } else {
            let ps = self.pause_started_ms.swap(0, Ordering::Relaxed);
            if ps > 0 {
                self.paused_total_ms
                    .fetch_add(now_millis().saturating_sub(ps), Ordering::Relaxed);
            }
        }
        if let Some(cap) = &self.capture {
            if self.paused {
                cap.pause();
            } else {
                cap.resume();
            }
        }
        self.capsule_paused.store(self.paused, Ordering::Relaxed);
    }

    // GNOME can leave an enabled extension inactive after a rapid reload.
    // Only recover that specific state, respecting both opt-out switches.
    #[cfg(target_os = "linux")]
    fn recover_capsule() {
        use std::process::Command;
        const UUID: &str = "opendialogue-capsule@opendialogue";
        let listed = |filter: &str| {
            Command::new("gnome-extensions").args(["list", filter]).output()
                .is_ok_and(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).lines().any(|l| l == UUID))
        };
        if !listed("--inactive") || !listed("--enabled") {
            return;
        }
        if !Command::new("gsettings").args(["get", "org.gnome.shell", "disable-user-extensions"])
            .output().is_ok_and(|o| o.status.success() && o.stdout == b"false\n") {
            return;
        }
        if Command::new("gnome-extensions").args(["disable", UUID]).status().is_ok_and(|s| s.success()) {
            std::thread::sleep(Duration::from_millis(800));
            let _ = Command::new("gnome-extensions").args(["enable", UUID]).status();
            std::thread::sleep(Duration::from_millis(800));
            if !listed("--active") {
                eprintln!("[capsule] GNOME did not activate the extension");
            }
        }
    }

    /// Background thread feeding the capsule: levels at 10 Hz, plus the
    /// Stop button's command file.
    fn start_capsule_writer(&mut self) {
        let Some(cap) = &self.capture else {
            return;
        };
        #[cfg(target_os = "linux")]
        std::thread::spawn(Self::recover_capsule);
        let mic = cap.mic_level.clone();
        let sys = cap.sys_level.clone();
        // Clear any stale capsule intents from a previous meeting
        // so they cannot pause/stop this one spuriously.
        let _ = std::fs::remove_file(capsule_stop_path());
        let _ = std::fs::remove_file(capsule_pause_path());
        self.capsule_stop_requested.store(false, Ordering::Relaxed);
        if let Ok(mut slot) = self.capsule_pause_intent.lock() {
            *slot = None;
        }
        self.capsule_writer_stop.store(false, Ordering::Relaxed);
        let stop_flag = self.capsule_writer_stop.clone();
        let requested = self.capsule_stop_requested.clone();
        let pause_intent = self.capsule_pause_intent.clone();
        let paused_flag = self.capsule_paused.clone();
        let paused_total = self.paused_total_ms.clone();
        let pause_started = self.pause_started_ms.clone();
        let started = self
            .started_at
            .unwrap_or_else(Instant::now)
            .checked_sub(Duration::from_secs_f64(self.resume_offset_secs))
            .unwrap_or_else(Instant::now);
        self.capsule_writer = Some(std::thread::spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                if capsule_stop_path().exists() {
                    let _ = std::fs::remove_file(capsule_stop_path());
                    eprintln!("[capsule] stop intent drained");
                    requested.store(true, Ordering::Relaxed);
                }
                if capsule_pause_path().exists() {
                    let text =
                        std::fs::read_to_string(capsule_pause_path()).unwrap_or_default();
                    let _ = std::fs::remove_file(capsule_pause_path());
                    // Explicit desired state from the pill; legacy
                    // "toggle" content flips the current state.
                    let desired = match text.trim() {
                        "pause" => Some(true),
                        "resume" => Some(false),
                        _ => Some(!paused_flag.load(Ordering::Relaxed)),
                    };
                    eprintln!(
                        "[capsule] pause intent '{}' -> desired={desired:?}",
                        text.trim()
                    );
                    if let Ok(mut slot) = pause_intent.lock() {
                        *slot = desired;
                    }
                }
                let paused_now = paused_flag.load(Ordering::Relaxed);
                let (m, s) = if paused_now {
                    (0.0, 0.0)
                } else {
                    (
                        mic.lock().map(|v| *v).unwrap_or(0.0),
                        sys.lock().map(|v| *v).unwrap_or(0.0),
                    )
                };
                let paused_ms = paused_total.load(Ordering::Relaxed)
                    + {
                        let ps = pause_started.load(Ordering::Relaxed);
                        if ps > 0 {
                            now_millis().saturating_sub(ps)
                        } else {
                            0
                        }
                    };
                let secs =
                    (started.elapsed().as_millis() as u64).saturating_sub(paused_ms) / 1000;
                write_capsule_state(true, m, s, secs, paused_now);
                std::thread::sleep(Duration::from_millis(100));
            }
        }));
    }

    fn open_meeting(&mut self, id: i64, cx: &mut Context<Self>) {
        let is_live = self.recording && self.current_meeting == Some(id);
        // Already showing the live rows: keep them (including
        // tentative streaming rows not yet committed to the DB).
        if !(is_live && self.showing_live) {
            self.segments.clear();
            if let Ok(conn) = store::open() {
                if let Ok(rows) = store::list_segments(&conn, id) {
                    self.segments = rows
                        .into_iter()
                        .map(|r| ShownSeg {
                            id: r.id,
                            speaker: r.speaker,
                            start_secs: r.start_secs,
                            text: r.text,
                        })
                        .collect();
                }
            }
        }
        self.selected = Some(id);
        self.showing_live = is_live;
        self.view = View::Transcript(id);
        self.load_speaker_customs(id);
        self.load_seg_formats();
        cx.notify();
    }

    fn toggle_recording(&mut self, cx: &mut Context<Self>) {
        if self.recording {
            self.stop_meeting();
            self.recording = false;
        } else {
            match self.start_meeting() {
                Ok(()) => {
                    self.recording = true;
                    self.start_capsule_writer();
                    self._ticks = Some(cx.spawn(async move |this, cx: &mut AsyncApp| {
                        loop {
                            cx.background_executor()
                                .timer(Duration::from_millis(200))
                                .await;
                            this.update(cx, |state, cx| {
                                if state.recording {
                                    let intent = state
                                        .capsule_pause_intent
                                        .lock()
                                        .ok()
                                        .and_then(|mut g| g.take());
                                    if let Some(desired) = intent {
                                        eprintln!(
                                            "[capsule] applying pause intent desired={desired} (paused={})",
                                            state.paused
                                        );
                                        if desired != state.paused {
                                            state.toggle_pause();
                                        }
                                    }
                                    if state
                                        .capsule_stop_requested
                                        .swap(false, Ordering::Relaxed)
                                    {
                                        state.stop_meeting();
                                        state.recording = false;
                                        cx.notify();
                                        return;
                                    }
                                    state.drain_utterances();
                                    cx.notify();
                                }
                            })
                            .ok();
                        }
                    }));
                }
                Err(e) => {
                    self.note = format!("Could not start recording: {e}");
                }
            }
        }
        cx.notify();
    }

    fn check_for_updates(&mut self, cx: &mut Context<Self>) {
        if matches!(
            self.update_state,
            updater::UpdateState::Checking | updater::UpdateState::Updating(_)
        ) {
            return;
        }
        self.update_state = updater::UpdateState::Checking;
        cx.notify();
        self._update_task = Some(cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { updater::check_latest_release() })
                .await;
            let _ = this.update(cx, |this, cx| {
                match res {
                    Ok(Some(asset)) => {
                        this.update_state = updater::UpdateState::Available(asset);
                    }
                    Ok(None) => {
                        this.update_state = updater::UpdateState::UpToDate;
                    }
                    Err(e) => {
                        this.update_state = updater::UpdateState::Error(e);
                    }
                }
                cx.notify();
            });
        }));
    }

    fn start_update(&mut self, cx: &mut Context<Self>) {
        let updater::UpdateState::Available(asset) = self.update_state.clone() else {
            return;
        };
        self.update_state = updater::UpdateState::Updating(asset.version.clone());
        cx.notify();
        self._update_task = Some(cx.spawn(async move |this, cx| {
            let res = cx
                .background_executor()
                .spawn(async move { updater::download_and_install(&asset) })
                .await;
            match res {
                Ok(exe_path) => {
                    #[cfg(not(target_os = "windows"))]
                    {
                        let _ = std::process::Command::new(&exe_path).spawn();
                    }
                    let _ = exe_path;
                    let _ = cx.update(|cx| cx.quit());
                }
                Err(e) => {
                    let _ = this.update(cx, |this, cx| {
                        this.update_state = updater::UpdateState::Error(e);
                        cx.notify();
                    });
                }
            }
        }));
    }

    fn update_badge_pill(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        match &self.update_state {
            updater::UpdateState::Available(asset) => h_flex()
                .id("home-update-now")
                .absolute()
                .top_3()
                .right(px(56.))
                .h(px(32.))
                .px_3()
                .gap_2()
                .items_center()
                .rounded_full()
                .bg(tag_tint("sky", 0.16))
                .hover(|this| this.bg(tag_tint("sky", 0.24)))
                .cursor_pointer()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.start_update(cx);
                    cx.stop_propagation();
                }))
                .child(
                    div()
                        .text_xs()
                        .font_medium()
                        .text_color(tag_ink("sky"))
                        .child(format!("{} available · Update now", asset.version)),
                )
                .into_any_element(),
            updater::UpdateState::Updating(ver) => h_flex()
                .absolute()
                .top_3()
                .right(px(56.))
                .h(px(32.))
                .px_3()
                .items_center()
                .rounded_full()
                .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                .child(
                    div()
                        .text_xs()
                        .font_medium()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.72))
                        .child(format!("Updating to {ver}…")),
                )
                .into_any_element(),
            _ => div().into_any_element(),
        }
    }

    /// Small zinc pill button used for row actions, chips, and nav.
    fn small_btn<F>(
        &self,
        id: String,
        label: String,
        active: bool,
        cx: &mut Context<Self>,
        on_click: F,
    ) -> gpui_kit::AnyElement
    where
        F: Fn(&mut Self, &mut Context<Self>) + 'static,
    {
        // Quiet text button: no border, no pill. Active state is a
        // soft wash with brighter text; idle text sits muted.
        let (bg, fg, hover_bg) = if active {
            (
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.10),
                gpui_kit::hsla(0.0, 0.0, 0.96, 1.0),
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.14),
            )
        } else {
            (
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.0),
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.07),
            )
        };
        div()
            .id(id)
            .px_2()
            .py_1()
            .rounded(px(8.))
            .bg(bg)
            .text_sm()
            .font_medium()
            .text_color(fg)
            .cursor_pointer()
            .hover(move |this| this.bg(hover_bg))
            .on_click(cx.listener(move |this, _, _, cx| {
                on_click(this, cx);
                cx.stop_propagation();
            }))
            .child(label)
            .into_any_element()
    }

    /// Pause/resume (while recording) + start/stop.
    /// Shared by the home hero and the transcript header.
    fn recording_controls(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        // One geometry for the whole pair, frozen in this builder
        // so Pause/Resume can never drift smaller than Start/Stop:
        // 40px tall pill, icon 18px, base semibold label.
        // Start is the zinc pill (same tokens as the Tags CTAs);
        // Stop turns rose (#e11d48) the
        // moment recording begins; Pause/Resume is a ghost pill
        // of the same size beside it.
        let pill = |id: &'static str,
                    icon: &'static str,
                    label: &'static str,
                    bg: gpui_kit::Hsla,
                    hover_bg: gpui_kit::Hsla,
                    fg: gpui_kit::Hsla| {
            div()
                .id(id)
                .h(px(40.))
                .pl(px(14.))
                .pr(px(20.))
                .rounded_full()
                .bg(bg)
                .text_color(fg)
                .flex()
                .items_center()
                .justify_center()
                .gap_2()
                .cursor_pointer()
                .hover(move |this| this.bg(hover_bg))
                .child(div().ml(px(2.)).child(huge_icon(icon, 18., fg)))
                .child(div().text_base().font_semibold().child(label))
        };
        let _ = theme;
        let fg_white = gpui_kit::hsla(0.0, 0.0, 1.0, 1.0);
        let soft = gpui_kit::hsla(0.0, 0.0, 0.92, 1.0);
        h_flex()
            .gap_2()
            .items_center()
            .child(if self.recording {
                pill(
                    "pause-toggle",
                    if self.paused { "play" } else { "pause" },
                    if self.paused { "Resume" } else { "Pause" },
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.08),
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.14),
                    soft,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_pause();
                    cx.notify();
                }))
                .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(if self.recording {
                pill(
                    "toggle-recording",
                    "stop",
                    "Stop recording",
                    gpui_kit::hsla(0.963, 0.77, 0.498, 1.0),
                    gpui_kit::hsla(0.963, 0.77, 0.56, 1.0),
                    fg_white,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_recording(cx);
                }))
            } else {
                pill(
                    "toggle-recording",
                    "play",
                    "Start recording",
                    gpui_kit::hsla(0.0, 0.0, 0.92, 1.0),
                    gpui_kit::hsla(0.0, 0.0, 1.0, 1.0),
                    gpui_kit::hsla(0.0, 0.0, 0.10, 1.0),
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_recording(cx);
                }))
            })
            .into_any_element()
    }

    /// Error banner (existing `note`) plus the quiet export status.
    fn banners(&self, theme: &gpui_kit::component::Theme) -> gpui_kit::AnyElement {
        if self.note.is_empty() && self.status_msg.is_none() {
            return div().into_any_element();
        }
        v_flex()
            .gap_2()
            .w_full()
            .child(if self.note.is_empty() {
                div().into_any_element()
            } else {
                div()
                    .w_full()
                    .px_3()
                    .py_2()
                    .rounded(px(12.))
                    .bg(gpui_kit::hsla(0.99, 0.72, 0.5, 0.08))
                    .text_sm()
                    .text_color(theme.danger)
                    .child(self.note.clone())
                    .into_any_element()
            })
            .child(match &self.status_msg {
                Some(msg) => div()
                    .w_full()
                    .px_1()
                    .py_1()
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(msg.clone())
                    .into_any_element(),
                None => div().into_any_element(),
            })
            .into_any_element()
    }

    /// Assigned tags as quiet chips (same treatment as the home
    /// table's tag cell), shown under the transcript title.
    fn meeting_tags_row(
        meeting: &store::Meeting,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let _ = theme;
        if meeting.tags.is_empty() {
            return div().into_any_element();
        }
        let mut row = h_flex().gap_1().flex_wrap().items_center();
        for tag in &meeting.tag_details {
            let ink = tag_ink(&tag.color);
            row = row.child(
                h_flex()
                    .gap_1()
                    .items_center()
                    .px_2()
                    .py_1()
                    .rounded_full()
                    .bg(tag_tint(&tag.color, 0.14))
                    .child(huge_icon(tag_icon_key(&tag.icon), 13., ink))
                    .child(
                        div()
                            .text_xs()
                            .font_medium()
                            .text_color(ink)
                            .child(tag.name.clone()),
                    ),
            );
        }
        row.into_any_element()
    }

    /// Toggle button + expanded assign strip for one meeting.
    /// Tags button for the transcript header. While open, its
    /// popover (see tags_popover) anchors under the button.
    fn tags_button(
        &self,
        meeting: &store::Meeting,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let mid = meeting.id;
        let expanded = self.expanded_tags_for == Some(mid);
        let accent = gpui_kit::hsla(0.553, 0.93, 0.48, 1.0);
        let button = h_flex()
            .id(format!("tags-btn-{}", mid))
            .gap_2()
            .items_center()
            .h(px(36.))
            .px_3()
            .rounded_full()
            .border_1()
            .border_color(if expanded {
                gpui_kit::hsla(0.553, 0.93, 0.48, 0.45)
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.10)
            })
            .bg(if expanded {
                gpui_kit::hsla(0.553, 0.93, 0.48, 0.12)
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
            })
            .cursor_pointer()
            .text_sm()
            .font_medium()
            .text_color(if expanded {
                accent
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.88)
            })
            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.expanded_tags_for = if this.expanded_tags_for == Some(mid) {
                    None
                } else {
                    Some(mid)
                };
                this.tag_popover_creating = false;
                cx.notify();
                cx.stop_propagation();
            }))
            .child(huge_icon(
                "tag",
                16.,
                if expanded {
                    accent
                } else {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.62)
                },
            ))
            .child("Tags")
            .into_any_element();
        div()
            .relative()
            .flex_shrink_0()
            .child(button)
            .child(self.tags_popover(meeting, window, cx))
            .into_any_element()
    }

    /// Small popover anchored under the Tags button: every tag as
    /// a checkable row, plus an inline new-tag creator. Painted
    /// through the deferred pass so it floats over the transcript.
    fn tags_popover(
        &self,
        meeting: &store::Meeting,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let mid = meeting.id;
        if self.expanded_tags_for != Some(mid) {
            return div().into_any_element();
        }
        let muted = cx.theme().muted_foreground;
        let accent = gpui_kit::hsla(0.553, 0.93, 0.48, 1.0);
        let wht = |a: f32| gpui_kit::hsla(0.0, 0.0, 1.0, a);

        let mut panel = v_flex()
            .gap_1()
            .w(px(300.))
            .p_1()
            .rounded(px(16.))
            .border_1()
            .border_color(wht(0.09))
            .bg(gpui_kit::hsla(0.0, 0.0, 0.11, 1.0))
            .shadow_lg()
            .occlude();
        panel = panel.child(
            h_flex()
                .w_full()
                .px_2()
                .pt_2()
                .pb_1()
                .items_center()
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(wht(0.92))
                        .child("Tags"),
                )
                .child(div().flex_1())
                .child(if meeting.tag_details.is_empty() {
                    div().into_any_element()
                } else {
                    div()
                        .text_xs()
                        .text_color(muted)
                        .child(format!("{} on this meeting", meeting.tag_details.len()))
                        .into_any_element()
                }),
        );

        if self.tags_list.is_empty() {
            panel = panel.child(
                div()
                    .px_2()
                    .py_2()
                    .text_sm()
                    .text_color(muted)
                    .child("No tags yet."),
            );
        }
        for info in &self.tags_list {
            let tid = info.id;
            let ink = tag_ink(&info.color);
            let active = meeting
                .tags
                .iter()
                .any(|t| t.eq_ignore_ascii_case(&info.name));
            panel = panel.child(
                h_flex()
                    .id(format!("tag-pop-{}-{}", mid, tid))
                    .gap_2()
                    .items_center()
                    .w_full()
                    .h(px(38.))
                    .px_2()
                    .rounded(px(12.))
                    .cursor_pointer()
                    .hover(|this| this.bg(wht(0.06)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.toggle_tag(mid, tid, cx);
                        cx.stop_propagation();
                    }))
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .px_2()
                            .py_1()
                            .rounded_full()
                            .bg(tag_tint(&info.color, 0.14))
                            .child(huge_icon(tag_icon_key(&info.icon), 13., ink))
                            .child(
                                div()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(ink)
                                    .child(info.name.clone()),
                            ),
                    )
                    .child(div().flex_1())
                    .child(if active {
                        huge_icon("check", 16., accent).into_any_element()
                    } else {
                        div().w(px(16.)).into_any_element()
                    }),
            );
        }
        panel = panel.child(div().mx_2().my_1().h(px(1.)).bg(wht(0.06)));

        if self.tag_popover_creating {
            let name_empty = self.tag_input.read(cx).value().trim().is_empty();
            let input_focused = self
                .tag_input
                .read(cx)
                .focus_handle(cx)
                .is_focused(window);
            panel = panel
                .child(
                    div()
                        .h(px(36.))
                        .w_full()
                        .px_3()
                        .rounded(px(12.))
                        .border_1()
                        .border_color(if input_focused {
                            wht(0.38)
                        } else {
                            wht(0.12)
                        })
                        .bg(wht(0.04))
                        .flex()
                        .items_center()
                        .on_key_down(cx.listener(
                            move |this, event: &KeyDownEvent, window, cx| {
                                if event.keystroke.key == "enter" {
                                    this.commit_new_tag(mid, window, cx);
                                    cx.stop_propagation();
                                }
                            },
                        ))
                        .child(
                            Input::new(&self.tag_input)
                                .flex_1()
                                .appearance(false)
                                .bordered(false)
                                .focus_bordered(false),
                        ),
                )
                .child(
                    div()
                        .px_2()
                        .pt_2()
                        .text_xs()
                        .text_color(muted)
                        .child("Colour"),
                );
            let mut swatches = h_flex().gap_2().flex_wrap().w_full().px_2().pt_1();
            for (key, _label) in TAG_COLORS {
                let selected = self.popover_tag_color == key;
                let key_owned = key.to_string();
                swatches = swatches.child(
                    div()
                        .id(format!("tag-pop-color-{key}"))
                        .size(px(26.))
                        .flex_shrink_0()
                        .rounded_full()
                        .border(if selected { px(2.) } else { px(1.) })
                        .border_color(if selected {
                            wht(0.90)
                        } else {
                            wht(0.12)
                        })
                        .bg(tag_swatch(key))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.popover_tag_color = key_owned.clone();
                            cx.notify();
                            cx.stop_propagation();
                        }))
                        .child(if selected {
                            huge_icon("check", 12., wht(0.95)).into_any_element()
                        } else {
                            div().into_any_element()
                        }),
                );
            }
            panel = panel
                .child(swatches)
                .child(
                    div()
                        .px_2()
                        .pt_2()
                        .text_xs()
                        .text_color(muted)
                        .child("Icon"),
                );
            let mut icons = h_flex().gap(px(6.)).flex_wrap().w_full().px_2().pt_1();
            for (key, _label) in TAG_ICONS {
                let selected = self.popover_tag_icon == key;
                let key_owned = key.to_string();
                icons = icons.child(
                    div()
                        .id(format!("tag-pop-icon-{key}"))
                        .size(px(32.))
                        .flex_shrink_0()
                        .rounded(px(10.))
                        .border_1()
                        .border_color(if selected {
                            wht(0.45)
                        } else {
                            wht(0.08)
                        })
                        .bg(if selected { wht(0.08) } else { wht(0.04) })
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|this| this.bg(wht(0.08)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.popover_tag_icon = key_owned.clone();
                            cx.notify();
                            cx.stop_propagation();
                        }))
                        .child(huge_icon(
                            key,
                            16.,
                            if selected { wht(0.95) } else { wht(0.62) },
                        )),
                );
            }
            panel = panel
                .child(icons)
                .child(
                    h_flex()
                        .justify_end()
                        .gap_2()
                        .w_full()
                        .px_2()
                        .pt_2()
                        .pb_1()
                        .child(
                            div()
                                .id("tag-pop-cancel")
                                .h(px(32.))
                                .px_3()
                                .rounded_full()
                                .border_1()
                                .border_color(wht(0.12))
                                .bg(wht(0.04))
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .text_xs()
                                .font_medium()
                                .text_color(wht(0.88))
                                .hover(|this| this.bg(wht(0.07)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.tag_popover_creating = false;
                                    cx.notify();
                                    cx.stop_propagation();
                                }))
                                .child("Cancel"),
                        )
                        .child(
                            div()
                                .id("tag-pop-create")
                                .h(px(32.))
                                .px_4()
                                .gap_1()
                                .rounded_full()
                                .bg(if name_empty {
                                    wht(0.06)
                                } else {
                                    gpui_kit::hsla(0.0, 0.0, 0.92, 1.0)
                                })
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor(if name_empty {
                                    gpui::CursorStyle::OperationNotAllowed
                                } else {
                                    gpui::CursorStyle::PointingHand
                                })
                                .text_xs()
                                .font_semibold()
                                .text_color(if name_empty {
                                    wht(0.45)
                                } else {
                                    gpui_kit::hsla(0.0, 0.0, 0.10, 1.0)
                                })
                                .hover(move |this| {
                                    this.bg(if name_empty {
                                        wht(0.06)
                                    } else {
                                        wht(1.0)
                                    })
                                })
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    if !name_empty {
                                        this.commit_new_tag(mid, window, cx);
                                    }
                                    cx.stop_propagation();
                                }))
                                .child(huge_icon(
                                    "plus",
                                    14.,
                                    if name_empty {
                                        wht(0.45)
                                    } else {
                                        gpui_kit::hsla(0.0, 0.0, 0.10, 1.0)
                                    },
                                ))
                                .child("Create"),
                        ),
                );
        } else {
            panel = panel.child(
                h_flex()
                    .id(format!("tag-pop-new-{}", mid))
                    .gap_2()
                    .items_center()
                    .w_full()
                    .h(px(38.))
                    .px_2()
                    .rounded(px(12.))
                    .cursor_pointer()
                    .hover(|this| this.bg(wht(0.06)))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.tag_popover_creating = true;
                        let handle = this.tag_input.read(cx).focus_handle(cx);
                        window.focus(&handle, cx);
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("plus", 16., wht(0.62)))
                    .child(
                        div()
                            .text_sm()
                            .font_medium()
                            .text_color(wht(0.88))
                            .child("New tag"),
                    ),
            );
        }

        deferred(
            div()
                .absolute()
                .top(px(44.))
                .right_0()
                .child(panel),
        )
        .into_any_element()
    }


    fn back_button(&self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        h_flex()
            .id("back-btn")
            .gap_2()
            .items_center()
            .h(px(36.))
            .px_3()
            .flex_shrink_0()
            .rounded_full()
            .border_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
            .cursor_pointer()
            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
            .on_click(cx.listener(|this, _, _, cx| {
                this.view = View::Home;
                cx.notify();
            }))
            .child(huge_icon(
                "arrow-left",
                16.,
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
            ))
            .child(
                div()
                    .text_sm()
                    .font_medium()
                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                    .child("Back"),
            )
            .into_any_element()
    }

    /// Tick/cross icon buttons that confirm or abandon a rename
    /// in progress (transcript header and home row alike).
    fn rename_confirm_cancel(&self, id: i64, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        h_flex()
            .gap_2()
            .items_center()
            .child(
                div()
                    .id(format!("rename-save-{}", id))
                    .size(px(36.))
                    .flex_shrink_0()
                    .rounded_full()
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit_rename(cx);
                        cx.stop_propagation();
                    }))
                    .child(huge_icon(
                        "check",
                        18.,
                        gpui_kit::hsla(0.0, 0.0, 0.72, 1.0),
                    )),
            )
            .child(
                div()
                    .id(format!("rename-cancel-{}", id))
                    .size(px(36.))
                    .flex_shrink_0()
                    .rounded_full()
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.cancel_rename(cx);
                        cx.stop_propagation();
                    }))
                    .child(huge_icon(
                        "cancel",
                        17.,
                        gpui_kit::hsla(0.972, 0.89, 0.68, 1.0),
                    )),
            )
            .into_any_element()
    }

    /// Display date for a meeting row: "Dec 10, 2026 · 21:30".
    fn meeting_when_parts(started_at: &str) -> (String, String) {
        match chrono::NaiveDateTime::parse_from_str(started_at, "%Y-%m-%dT%H:%M:%S") {
            Ok(t) => (
                t.format("%b %d, %Y").to_string(),
                t.format("%I:%M %p").to_string(),
            ),
            Err(_) => (started_at.to_string(), String::new()),
        }
    }

    fn meeting_when(started_at: &str) -> String {
        let (date, time) = Self::meeting_when_parts(started_at);
        if time.is_empty() {
            date
        } else {
            format!("{date} · {time}")
        }
    }

    /// Floating pill anchored above the pagination, shown while the
    /// group selection is non-empty: count, group download (Markdown),
    /// assign one tag to all selected, group delete, and clear. The
    /// tag panel opens above the pill.
    fn group_action_overlay(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        if self.selected_ids.is_empty() {
            return div().into_any_element();
        }
        let ink = gpui_kit::hsla(0.0, 0.0, 1.0, 0.88);
        let muted_icon = gpui_kit::hsla(0.0, 0.0, 1.0, 0.62);
        let rose = gpui_kit::hsla(0.972, 0.89, 0.68, 1.0);
        let green_icon = gpui_kit::hsla(0.394, 0.77, 0.62, 1.0);
        let divider = || {
            div()
                .w(px(1.))
                .h(px(20.))
                .mx_1()
                .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                .into_any_element()
        };

        // Tag-assign panel (existing tags only; new tags are created
        // in Settings or the transcript view).
        let tag_panel: gpui_kit::AnyElement = if self.group_tag_open {
            let mut panel = v_flex()
                .gap_1()
                .w(px(208.))
                .p_2()
                .rounded(px(16.))
                .border_1()
                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                .bg(gpui_kit::hsla(0.0, 0.0, 0.12, 0.98))
                .shadow_lg()
                .child(
                    div()
                        .px_3()
                        .pt_1()
                        .text_sm()
                        .font_semibold()
                        .text_color(theme.muted_foreground)
                        .child("Assign tag"),
                );
            if self.tags_list.is_empty() {
                panel = panel.child(
                    div()
                        .px_3()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("No tags yet. Create one in Settings."),
                );
            }
            for info in &self.tags_list {
                let tid = info.id;
                let name = &info.name;
                panel = panel.child(
                    div()
                        .id(format!("group-tag-{}", tid))
                        .px_3()
                        .py_2()
                        .my(px(-2.))
                        .rounded(px(12.))
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.assign_tag_to_selected(tid, cx);
                            cx.stop_propagation();
                        }))
                        .child(
                            h_flex()
                                .gap_2()
                                .items_center()
                                .child(huge_icon(
                                    tag_icon_key(&info.icon),
                                    15.,
                                    tag_ink(&info.color),
                                ))
                                .child(
                                    div()
                                        .text_sm()
                                        .text_color(ink)
                                        .child(name.clone()),
                                ),
                        ),
                );
            }
            panel.into_any_element()
        } else {
            div().into_any_element()
        };

        let pill = h_flex()
            .items_center()
            .gap_1()
            .px_3()
            .py_1()
            .rounded_full()
            .border_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
            .bg(gpui_kit::hsla(0.0, 0.0, 0.12, 0.98))
            .shadow_lg()
            .child(
                div()
                    .px_2()
                    .text_sm()
                    .font_medium()
                    .text_color(ink)
                    .child(format!("{} selected", self.selected_ids.len())),
            )
            .child(divider())
            .child(
                h_flex()
                    .id("group-download")
                    .gap_2()
                    .items_center()
                    .px_3()
                    .py_2()
                    .rounded_full()
                    .cursor_pointer()
                    .text_sm()
                    .font_medium()
                    .text_color(ink)
                    .hover(|this| this.bg(gpui_kit::hsla(0.394, 0.77, 0.60, 0.14)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.group_download(cx);
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("download", 16., green_icon))
                    .child("Download"),
            )
            .child(
                h_flex()
                    .id("group-tag-btn")
                    .gap_2()
                    .items_center()
                    .px_3()
                    .py_2()
                    .rounded_full()
                    .cursor_pointer()
                    .text_sm()
                    .font_medium()
                    .text_color(ink)
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.group_tag_open = !this.group_tag_open;
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("tag", 16., muted_icon))
                    .child("Tag"),
            )
            .child(
                h_flex()
                    .id("group-delete")
                    .gap_2()
                    .items_center()
                    .px_3()
                    .py_2()
                    .rounded_full()
                    .cursor_pointer()
                    .text_sm()
                    .font_medium()
                    .text_color(rose)
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.85, 0.60, 0.14)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.ask_group_delete(cx);
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("trash", 16., rose))
                    .child("Delete"),
            )
            .child(divider())
            .child(
                div()
                    .id("group-clear")
                    .px_3()
                    .py_2()
                    .rounded_full()
                    .cursor_pointer()
                    .text_sm()
                    .font_medium()
                    .text_color(theme.muted_foreground)
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.selected_ids.clear();
                        this.group_tag_open = false;
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child("Clear"),
            );

        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom(px(80.))
            .flex()
            .justify_center()
            .child(
                v_flex()
                    .items_center()
                    .gap_2()
                    // Clicks anywhere on the pill or its tag panel stop
                    // here, so they never reach a row behind them.
                    .child(
                        div()
                            .id("group-tag-stop")
                            .occlude()
                            .on_click(|_, _, cx| cx.stop_propagation())
                            .child(tag_panel),
                    )
                    .child(
                        div()
                            .id("group-pill-stop")
                            .occlude()
                            .on_click(|_, _, cx| cx.stop_propagation())
                            .child(pill),
                    ),
            )
            .into_any_element()
    }

    fn home_view(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        viewport_h: f32,
    ) -> gpui_kit::AnyElement {
        let theme = cx.theme().clone();
        // Search pill active state follows the input's real focus; the
        // search subscription notifies on Focus/Blur so this re-renders.
        let search_focused = self
            .search
            .read(cx)
            .focus_handle(cx)
            .is_focused(window);
        let search_icon_color = if search_focused {
            gpui_kit::hsla(0.0, 0.0, 1.0, 0.85)
        } else {
            theme.muted_foreground
        };
        let search_border_color = if search_focused {
            gpui_kit::hsla(0.0, 0.0, 1.0, 0.30)
        } else {
            gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
        };

        // --- Hero strip (compact) ---
        // --- Hero: one sentence over the grass photo, bottom
        // fading into the app background so the image melts in. ---
        let plain_piece = |text: &str| {
            div()
                .text_xl()
                .font_medium()
                .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.78))
                .child(text.to_string())
                .into_any_element()
        };
        let accent_num = |text: String| {
            div()
                .text_2xl()
                // SF Pro Display: static faces, so MEDIUM resolves
                // to a real medium face (the variable SF Pro only
                // has Regular). Medium: semibold still overshot;
                // this is just slightly bolder than regular.
                .font_family("SF Pro Display")
                .font_medium()
                .text_color(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                .child(text)
                .into_any_element()
        };
        let mut sentence_row = h_flex().gap_2().flex_wrap().items_center().w_full();
        if self.stats_total == 0 {
            sentence_row = sentence_row.child(plain_piece(
                "Start a meeting and this is where your speaking time adds up.",
            ));
        } else if self.stats_words == 0 {
            // Meetings exist but nothing was transcribed yet (empty
            // test recordings persist), so only the count reads true.
            sentence_row = sentence_row
                .child(plain_piece("You've had"))
                .child(accent_num(fmt_words(self.stats_total.max(0) as usize)))
                .child(plain_piece(if self.stats_total == 1 {
                    "meeting so far."
                } else {
                    "meetings so far."
                }));
        } else {
            sentence_row = sentence_row
                .child(plain_piece("You've spoken for"))
                .child(Self::duration_group(self.stats_total_secs, ""))
                .child(plain_piece("across"))
                .child(accent_num(fmt_words(self.stats_words)))
                .child(plain_piece(if self.stats_words == 1 {
                    "word in"
                } else {
                    "words in"
                }))
                .child(accent_num(fmt_words(self.stats_total.max(0) as usize)))
                .child(plain_piece(if self.stats_total == 1 {
                    "meeting."
                } else {
                    "meetings."
                }));
        }
        let hero = v_flex()
            .gap_2()
            .w_full()
            .child(
                div()
                    .relative()
                    .w_full()
                    .h(px(300.))
                    // User photo first (bottom layer): full-bleed
                    // hero background, with the stats sentence
                    // layer rendering above it. The dot-wave field
                    // stays as a fallback if the asset ever fails.
                    .child(if let Some(bg) = hero_bg_image() {
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .top_0()
                            .bottom_0()
                            .overflow_hidden()
                            .child(img(bg).w_full().h_full().object_fit(ObjectFit::Cover))
                            .into_any_element()
                    } else {
                        div()
                            .absolute()
                            .right_0()
                            .top_0()
                            .bottom_0()
                            .w(px(1150.))
                            .pr_8()
                            .flex()
                            .items_center()
                            .justify_end()
                            .child(Self::hero_wave(self.hero_style))
                            .into_any_element()
                    })
                    // Bottom fade: stepped alpha strips in the page
                    // background colour melt the photo's lower edge
                    // into the page, so no hard boundary shows.
                    .child({
                        let bg = theme.background;
                        let mut fade = v_flex()
                            .absolute()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .h(px(96.));
                        for i in 0..12 {
                            let t = (i + 1) as f32 / 12.0;
                            fade = fade.child(
                                div()
                                    .h(px(8.))
                                    .w_full()
                                    .bg(gpui_kit::hsla(bg.h, bg.s, bg.l, t * t)),
                            );
                        }
                        fade
                    })
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .right_0()
                            .top_0()
                            .bottom_0()
                            .pl(px(64.))
                            .pr(px(450.))
                            .flex()
                            .flex_col()
                            .justify_center()
                            .child(sentence_row),
                    )
                    .child(self.update_badge_pill(cx))
                    .child(
                        div()
                            .id("settings-icon")
                            .absolute()
                            .top_3()
                            .right_4()
                            .size(px(32.))
                            .rounded(px(8.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.refresh_mic_sources();
                                this.refresh_sys_sources();
                                this.shortcut = load_shortcut();
                                this.sort_menu = None;
                                this.settings_open = true;
                                cx.notify();
                            }))
                            .child(huge_icon(
                                "settings",
                                18.,
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                            )),
                    )
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .w_full()
                    .px(px(64.))
                    .child(
                        div()
                            .w(px(300.))
                            .flex_1()
                            .child(
                                div()
                                    .id("search-pill")
                                    .w_full()
                                    .h(px(40.))
                                    .rounded(px(18.))
                                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                                    .border_1()
                                    .border_color(search_border_color)
                                    .flex()
                                    .items_center()
                                    .gap_1()
                                    .px_4()
                                    .cursor_text()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            let handle =
                                                this.search.read(cx).focus_handle(cx);
                                            window.focus(&handle, cx);
                                        }),
                                    )
                                    .child(huge_icon("search", 16., search_icon_color))
                                    .child(
                                        Input::new(&self.search)
                                            .flex_1()
                                            .text_base()
                                            .appearance(false)
                                            .bordered(false)
                                            .focus_bordered(false),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .id("sort-btn")
                            .flex()
                            .items_center()
                            .gap_1()
                            .px_2()
                            .py_1()
                            .rounded(px(12.))
                            .text_base()
                            .font_medium()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.62))
                            .cursor_pointer()
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, _, cx| {
                                    let here = Some((
                                        f32::from(event.position.x),
                                        f32::from(event.position.y),
                                    ));
                                    this.sort_menu =
                                        if this.sort_menu == here { None } else { here };
                                    cx.notify();
                                }),
                            )
                            .child(format!("Sort: {}", sort_label(self.sort)))
                            .child(huge_icon(
                                "chevron-down",
                                14.,
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                            )),
                    )
                    .child(div().flex_1())
                    .child(self.recording_controls(cx, &theme))
            );

        // --- Meetings table ---
        let list_area = if self.meetings.is_empty() {
            let (head, sub) = if self.stats_total == 0 {
                (
                    "No meetings yet",
                    "Start a meeting and its transcript will appear here.",
                )
            } else {
                ("No matches", "Try a different search or tag.")
            };
            div()
                .relative()
                .flex_1()
                .min_h_0()
                .w_full()
                .child(
                    v_flex()
                        .items_center()
                        .gap_3()
                        .w_full()
                        .px(px(64.))
                        .py_10()
                        .child(div().text_base().font_medium().child(head))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(sub),
                        ),
                )
                .into_any_element()
        } else {
            let page_start = self.page * 10;
            let total = self.meetings.len();
            let pages = ((total + 9) / 10).max(1);
            let mut list = v_flex().gap_0().w_full().items_stretch().px(px(64.));
            // Consecutive selected rows form one visual block: each
            // row needs its run position (first/last/length) so the
            // selected rounding lands only on the block's outer
            // corners. Computed over this page's rows.
            let page_items: Vec<store::Meeting> = self
                .meetings
                .iter()
                .skip(page_start)
                .take(10)
                .cloned()
                .collect();
            let sel_flags: Vec<bool> = page_items
                .iter()
                .map(|m| self.selected_ids.contains(&m.id))
                .collect();
            for (i, meeting) in page_items.iter().enumerate() {
                let serial = page_start + i + 1;
                let (run_first, run_last, run_len) = if sel_flags[i] {
                    let first = i == 0 || !sel_flags[i - 1];
                    let last = i + 1 >= sel_flags.len() || !sel_flags[i + 1];
                    let mut len = 1usize;
                    let mut j = i;
                    while j > 0 && sel_flags[j - 1] {
                        len += 1;
                        j -= 1;
                    }
                    let mut j = i;
                    while j + 1 < sel_flags.len() && sel_flags[j + 1] {
                        len += 1;
                        j += 1;
                    }
                    (first, last, len)
                } else {
                    (false, false, 1)
                };
                list = list.child(self.meeting_row(
                    meeting, cx, &theme, serial, run_first, run_last, run_len,
                ));
            }
            let pagination: gpui_kit::AnyElement = if pages > 1 {
                let cur = self.page + 1;
                let items = Self::page_items(pages, cur);
                let prev_enabled = self.page > 0;
                let prev_btn: gpui_kit::AnyElement = if prev_enabled {
                    div()
                        .id("page-prev")
                        .w(px(32.))
                        .h(px(32.))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.page = this.page.saturating_sub(1);
                            this.list_scroll.set_offset(Point::default());
                            cx.notify();
                        }))
                        .child(huge_icon(
                            "chevron-left",
                            16.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.82),
                        ))
                        .into_any_element()
                } else {
                    div()
                        .w(px(32.))
                        .h(px(32.))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(huge_icon(
                            "chevron-left",
                            16.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.3),
                        ))
                        .into_any_element()
                };
                let next_enabled = self.page + 1 < pages;
                let next_btn: gpui_kit::AnyElement = if next_enabled {
                    div()
                        .id("page-next")
                        .w(px(32.))
                        .h(px(32.))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.page = (this.page + 1).min(pages - 1);
                            this.list_scroll.set_offset(Point::default());
                            cx.notify();
                        }))
                        .child(huge_icon(
                            "chevron",
                            16.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.82),
                        ))
                        .into_any_element()
                } else {
                    div()
                        .w(px(32.))
                        .h(px(32.))
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(huge_icon(
                            "chevron",
                            16.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.3),
                        ))
                        .into_any_element()
                };
                let mut nums = h_flex().gap_1().items_center();
                for item in items {
                    match item {
                        None => {
                            nums = nums.child(
                                div()
                                    .w(px(32.))
                                    .h(px(32.))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .text_sm()
                                    .text_color(theme.muted_foreground)
                                    .child("\u{2026}"),
                            );
                        }
                        Some(p) => {
                            let active = p == cur;
                            let idx = p - 1;
                            let btn: gpui_kit::AnyElement = if active {
                                div()
                                    .id(format!("page-{}", p))
                                    .w(px(32.))
                                    .h(px(32.))
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 0.08, 1.0))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.page = idx;
                                        this.list_scroll.set_offset(Point::default());
                                        cx.notify();
                                    }))
                                    .child(format!("{}", p))
                                    .into_any_element()
                            } else {
                                div()
                                    .id(format!("page-{}", p))
                                    .w(px(32.))
                                    .h(px(32.))
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .hover(|this| {
                                        this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                                    })
                                    .text_sm()
                                    .font_medium()
                                    .text_color(theme.muted_foreground)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.page = idx;
                                        this.list_scroll.set_offset(Point::default());
                                        cx.notify();
                                    }))
                                    .child(format!("{}", p))
                                    .into_any_element()
                            };
                            nums = nums.child(btn);
                        }
                    }
                }
                h_flex()
                    .gap_3()
                    .items_center()
                    .justify_center()
                    .w_full()
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(prev_btn)
                            .child(nums)
                            .child(next_btn),
                    )
                    .into_any_element()
            } else {
                div().into_any_element()
            };
            let balanced_gap = ((viewport_h - 1020.0) / 5.0).clamp(0.0, 56.0);
            v_flex()
                .gap_0()
                .flex_1()
                .min_h_0()
                .w_full()
                .child(div().h(px(balanced_gap)))
                .child(div().px(px(64.)).child(Self::table_header(&theme)))
                .child(
                    div()
                        .relative()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .child(
                            div()
                                .id("home-list-scroll")
                                .absolute()
                                .top_0()
                                .left_0()
                                .right_0()
                                .bottom_0()
                                .overflow_y_scroll()
                                .track_scroll(&self.list_scroll)
                                .child(list),
                        )
                        .child(scroll_bar(&self.list_scroll)),
                )
                .child(div().px(px(64.)).py_2().child(pagination))
                .into_any_element()
        };

        let mut root = v_flex()
            .relative()
            .flex_1()
            .min_h_0()
            .h_full()
            .w_full()
            .bg(theme.background)
            .pb_4()
            .gap_2()
            .child(hero);
        if !self.note.is_empty() || self.status_msg.is_some() {
            root = root.child(div().px(px(64.)).child(self.banners(&theme)));
        }
        root.child(list_area).into_any_element()
    }

    fn menu_separator() -> gpui_kit::AnyElement {
        div()
            .w_full()
            .h(px(1.))
            .my_1()
            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
            .into_any_element()
    }

    /// A duration ("22m 25s") with only the digits in accent blue;
    /// unit letters stay soft white at the same size.
    fn duration_group(secs: i64, suffix: &str) -> gpui_kit::AnyElement {
        let text = fmt_total(secs);
        let mut tokens: Vec<(String, bool)> = Vec::new();
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c.is_ascii_digit() {
                let mut num = c.to_string();
                while matches!(chars.peek(), Some(d) if d.is_ascii_digit()) {
                    num.push(chars.next().unwrap());
                }
                tokens.push((num, true));
            } else {
                tokens.push((c.to_string(), false));
            }
        }
        let last = tokens.len().saturating_sub(1);
        let mut row = h_flex().items_center().gap_0();
        for (i, (tok, is_num)) in tokens.into_iter().enumerate() {
            if tok == " " {
                row = row.child(div().w(px(6.)));
            } else if is_num {
                row = row.child(
                    div()
                        .text_2xl()
                        .font_family("SF Pro Display")
                        .font_medium()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                        .child(tok),
                );
            } else {
                let label = if i == last {
                    format!("{}{}", tok, suffix)
                } else {
                    tok
                };
                row = row.child(
                    div()
                        .text_2xl()
                        .font_medium()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.78))
                        .child(label),
                );
            }
        }
        row.into_any_element()
    }

    /// Shared height field for the hero dot wave: three layered
    /// valley ridge lines, like the dotted mountain contours in
    /// the reference. Each layer is a crest curve whose peaks
    /// and valley come from gaussian bumps on a mirrored tile
    /// coordinate (520 px period, mirrored at tile edges so
    /// neighbouring valleys are symmetric). Value peaks on the
    /// crest and falls off sharply above it and gently below,
    /// leaving a sparse dot trail under each ridge. Layers sit
    /// at increasing depth (far ridge higher and fainter, front
    /// ridge lower and strongest). Motion is a slow horizontal
    /// drift plus a small crest wobble, both sine driven so the
    /// 16 s loop wraps seamlessly. Edge fades melt the field
    /// into the hero background (long fade on the left, where
    /// it passes behind the stats sentence).
    fn hero_field(x: f32, y: f32, phase: f32, w: f32, h: f32) -> f32 {
        let drift = phase.sin() * 14.0;
        let period = 520.0f32;
        let px_ = (x + drift).rem_euclid(2.0 * period);
        let xm = if px_ < period {
            px_ / period
        } else {
            2.0 - px_ / period
        };
        let und = |m: f32| {
            let g = |c: f32, s: f32| (-((m - c) * (m - c)) / (2.0 * s * s)).exp();
            0.10 * g(0.30, 0.18) - 0.07 * g(0.62, 0.14) + 0.06 * g(0.85, 0.10)
        };
        let fy = y / h;
        let mut v = 0.0f32;
        // (base height, amplitude, tile shift, sigma above, sigma below)
        for (base, amp, shift, sa, sb) in [
            (0.40f32, 0.55f32, -0.04f32, 0.020f32, 0.075f32),
            (0.51, 0.75, 0.0, 0.024, 0.090),
            (0.63, 1.0, 0.04, 0.028, 0.110),
        ] {
            let m = (xm + shift).clamp(0.0, 1.0);
            let yc = base - und(m) + 0.008 * (phase + xm * 6.2831 + base * 10.0).sin();
            let d = fy - yc;
            let s = if d < 0.0 { sa } else { sb };
            v = v.max(amp * (-(d * d) / (2.0 * s * s)).exp());
        }
        let fx = (x / (w * 0.45)).clamp(0.0, 1.0).powf(0.8)
            * (((w - x) / (w * 0.18)).clamp(0.0, 1.0)).powf(0.7);
        let fy_mask = (y / (h * 0.25)).clamp(0.0, 1.0).powf(0.7)
            * (((h - y) / (h * 0.30)).clamp(0.0, 1.0)).powf(0.7);
        (v * fx.min(1.0) * fy_mask.min(1.0)).clamp(0.0, 1.0)
    }

    /// Ambient dotted ridges at the hero's right edge. One height
    /// field feeds three renderers: halftone dots and ordered
    /// dithering as canvas quads (no per-dot layout nodes), or an
    /// ASCII ramp as a single mono text block. White on near
    /// black only — no blue anywhere in the field.
    fn hero_wave(style: HeroWaveStyle) -> gpui_kit::AnyElement {
        let idx = match style {
            HeroWaveStyle::Halftone => 0usize,
            HeroWaveStyle::Dithered => 1,
            HeroWaveStyle::Ascii => 2,
        };
        div()
            .w(px(1118.))
            .h(px(300.))
            .with_animation(
                ("hero-field", idx),
                Animation::new(Duration::from_millis(16_000))
                    .repeat()
                    .with_max_fps(30.0),
                move |this, delta| {
                    let phase = delta * std::f32::consts::TAU;
                    match style {
                        HeroWaveStyle::Ascii => {
                            this.child(Self::hero_ascii(phase))
                        }
                        _ => this.child(
                            canvas(
                                move |bounds, _window, _cx| {
                                    Self::hero_dots(bounds, phase, style == HeroWaveStyle::Dithered)
                                },
                                |_bounds, quads, window, _cx| {
                                    for q in quads {
                                        window.paint_quad(q);
                                    }
                                },
                            )
                            .size_full(),
                        ),
                    }
                },
            )
            .into_any_element()
    }

    /// Prepaint pass for the halftone/dithered variants: one quad
    /// per painted dot over a 7 px grid.
    fn hero_dots(
        area: Bounds<Pixels>,
        phase: f32,
        dithered: bool,
    ) -> Vec<PaintQuad> {
        const BAYER: [[f32; 4]; 4] = [
            [0.0, 8.0, 2.0, 10.0],
            [12.0, 4.0, 14.0, 6.0],
            [3.0, 11.0, 1.0, 9.0],
            [15.0, 7.0, 13.0, 5.0],
        ];
        let w = f32::from(area.size.width);
        let h = f32::from(area.size.height);
        let ox = f32::from(area.origin.x);
        let oy = f32::from(area.origin.y);
        let pitch = 7.0f32;
        let cols = (w / pitch).floor() as usize;
        let rows = (h / pitch).floor() as usize;
        let mut quads = Vec::with_capacity(cols * rows);
        for gy in 0..rows {
            for gx in 0..cols {
                let x = gx as f32 * pitch + pitch * 0.5;
                let y = gy as f32 * pitch + pitch * 0.5;
                let hv = Self::hero_field(x, y, phase, w, h);
                let (r, alpha) = if dithered {
                    let thr = (BAYER[gy % 4][gx % 4] + 0.5) / 16.0;
                    if hv <= thr {
                        continue;
                    }
                    (1.2 + 0.8 * hv, 0.25 + 0.65 * hv)
                } else {
                    if hv < 0.04 {
                        continue;
                    }
                    (0.4 + 2.2 * hv.powf(1.5), 0.08 + 0.75 * hv)
                };
                let color = gpui_kit::hsla(0.0, 0.0, 1.0, alpha);
                quads.push(quad(
                    Bounds {
                        origin: gpui::point(px(ox + x - r), px(oy + y - r)),
                        size: gpui::size(px(r * 2.0), px(r * 2.0)),
                    },
                    Corners::all(px(r)),
                    color,
                    gpui_kit::Edges::all(px(0.0)),
                    color,
                    BorderStyle::Solid,
                ));
            }
        }
        quads
    }

    /// ASCII variant: the same field sampled onto a mono grid,
    /// one text block so glyph shaping stays cached.
    fn hero_ascii(phase: f32) -> gpui_kit::AnyElement {
        let (w, h) = (1118.0f32, 300.0f32);
        let (cols, rows) = (165usize, 27usize);
        let ramp: Vec<char> = " .:*#@".chars().collect();
        let mut text = String::with_capacity((cols + 1) * rows);
        for gy in 0..rows {
            for gx in 0..cols {
                let x = (gx as f32 + 0.5) * w / cols as f32;
                let y = (gy as f32 + 0.5) * h / rows as f32;
                let hv = Self::hero_field(x, y, phase, w, h);
                let idx = if hv < 0.03 {
                    0
                } else {
                    ((hv * ramp.len() as f32).floor() as usize)
                        .min(ramp.len() - 1)
                };
                text.push(ramp[idx]);
            }
            if gy + 1 < rows {
                text.push('\n');
            }
        }
        div()
            .w(px(1118.))
            .h(px(300.))
            .font_family("DejaVu Sans Mono")
            .text_size(px(11.))
            .line_height(px(11.))
            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.55))
            .child(text)
            .into_any_element()
    }

    /// Sort + tag filter dropdown, anchored at the click point
    /// and rendered at window level like the row menu.
    fn sort_menu_panel(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        window: &Window,
    ) -> gpui_kit::AnyElement {
        let Some((x, y)) = self.sort_menu else {
            return div().into_any_element();
        };
        let radio = |active: bool| {
            div()
                .size(px(18.))
                .rounded_full()
                .border_1()
                .border_color(if active {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.9)
                } else {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.35)
                })
                .flex()
                .items_center()
                .justify_center()
                .flex_shrink_0()
                .child(if active {
                    div()
                        .size(px(8.))
                        .rounded_full()
                        .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.95))
                        .into_any_element()
                } else {
                    div().into_any_element()
                })
                .into_any_element()
        };
        let heading = |text: &str| {
            div()
                .px_3()
                .pt_1()
                .text_sm()
                .font_semibold()
                .text_color(theme.muted_foreground)
                .child(text.to_string())
                .into_any_element()
        };
        let mut panel = v_flex()
            .gap_1()
            .w(px(208.))
            .p_2()
            .rounded(px(16.))
            .border_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
            .bg(gpui_kit::hsla(0.0, 0.0, 0.12, 0.98))
            .shadow_lg()
            .child(heading("Sort by"));
        let sort_options = [
            (store::MeetingSort::Newest, "Newest first"),
            (store::MeetingSort::Oldest, "Oldest first"),
            (store::MeetingSort::Longest, "Longest first"),
            (store::MeetingSort::Shortest, "Shortest first"),
            (store::MeetingSort::TitleAsc, "Name (A–Z)"),
        ];
        for (sort, label) in sort_options {
            let active = self.sort == sort;
            panel = panel.child(
                div()
                    .id(format!("sort-opt-{:?}", sort))
                    .px_3()
                    .py_2()
                    .my(px(-2.))
                    .rounded(px(12.))
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.sort = sort;
                        this.page = 0;
                        this.sort_menu = None;
                        this.reload_meetings();
                        cx.notify();
                    }))
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(radio(active))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                    .child(label),
                            ),
                    ),
            );
        }
        panel = panel
            .child(Self::menu_separator())
            .child(heading("Tag"));
        let all_active = self.tag_filter.is_none();
        panel = panel.child(
            div()
                .id("sort-tag-all")
                .px_3()
                .py_2()
                .my(px(-2.))
                .rounded(px(12.))
                .cursor_pointer()
                .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.tag_filter = None;
                    this.page = 0;
                    this.sort_menu = None;
                    this.reload_meetings();
                    cx.notify();
                }))
                .child(
                    h_flex()
                        .gap_3()
                        .items_center()
                        .child(radio(all_active))
                        .child(
                            div()
                                .text_sm()
                                .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                .child("All meetings"),
                        ),
                ),
        );
        for info in &self.tags_list {
            let tid = info.id;
            let name = &info.name;
            let active = self.tag_filter == Some(tid);
            panel = panel.child(
                div()
                    .id(format!("sort-tag-{}", tid))
                    .px_3()
                    .py_2()
                    .my(px(-2.))
                    .rounded(px(12.))
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.tag_filter = Some(tid);
                        this.page = 0;
                        this.sort_menu = None;
                        this.reload_meetings();
                        cx.notify();
                    }))
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(radio(active))
                            .child(huge_icon(
                                tag_icon_key(&info.icon),
                                15.,
                                tag_ink(&info.color),
                            ))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                    .child(name.clone()),
                            ),
                    ),
            );
        }

        let vp = window.viewport_size();
        let vw = f32::from(vp.width);
        let vh = f32::from(vp.height);
        let menu_w = 208.0f32;
        let menu_h = 340.0f32;
        let left = (x + 8.0).clamp(8.0, (vw - menu_w - 8.0).max(8.0));
        let top = if y + menu_h + 8.0 > vh {
            (y - menu_h - 6.0).max(8.0)
        } else {
            y + 8.0
        };
        div()
            .absolute()
            .left(px(left))
            .top(px(top))
            .child(panel)
            .into_any_element()
    }

    /// Page list for the pagination row: first, last, and neighbours
    /// of `cur` (1-based). A gap hiding exactly one page shows that
    /// page's number; an ellipsis (None) appears only when it hides
    /// more than one page.
    fn page_items(pages: usize, cur: usize) -> Vec<Option<usize>> {
        let mut wanted: Vec<usize> =
            vec![1, pages, cur, cur.saturating_sub(1), cur + 1];
        wanted.retain(|&p| p >= 1 && p <= pages);
        wanted.sort_unstable();
        wanted.dedup();
        let mut items: Vec<Option<usize>> = Vec::new();
        let mut prev_p = 0usize;
        for p in wanted {
            if prev_p > 0 && p > prev_p + 1 {
                if p == prev_p + 2 {
                    items.push(Some(prev_p + 1));
                } else {
                    items.push(None);
                }
            }
            items.push(Some(p));
            prev_p = p;
        }
        items
    }

    /// Column header for the home table. Widths match meeting_row.
    fn table_header(theme: &gpui_kit::component::Theme) -> gpui_kit::AnyElement {
        // Hierarchy by shade: titles 1.0 white, headers 0.82, secondary
        // values (date/time/duration/serial) 0.52. Headers read as
        // group labels clearly above their muted values, below titles.
        let header_color = gpui_kit::hsla(0.0, 0.0, 0.82, 1.0);
        let _ = theme;
        let label = |icon: &str, text: &str| {
            h_flex()
                .gap_1()
                .items_center()
                .child(huge_icon(icon, 18., header_color))
                .child(
                    div()
                        .text_base()
                        .font_semibold()
                        .text_color(header_color)
                        .child(text.to_string()),
                )
        };
        h_flex()
            .gap_9()
            .items_center()
            .w_full()
            .px_1()
            .py_1()
            .border_b_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
            .child(
                // gap_4 (not the rows' gap_2) puts the doc icon exactly
                // over the row title start: header px_1 4 + # slot 28 +
                // gap 16 = 48, matching row 4 + serial 28 + gap 8 +
                // title gap 8 = 48.
                h_flex()
                    .gap_4()
                    .items_center()
                    .flex_1()
                    .child(
                        div()
                            .w(px(28.))
                            .text_right()
                            .text_base()
                            .font_semibold()
                            .text_color(header_color)
                            .child("#"),
                    )
                    .child(label("doc", "Name")),
            )
            .child(div().w(px(110.)).child(label("calendar", "Date")))
            .child(div().w(px(72.)).child(label("clock", "Time")))
            .child(
                div()
                    .w(px(88.))
                    .flex()
                    .justify_center()
                    .child(label("timer", "Duration")),
            )
            .child(div().w(px(200.)).child(label("tag", "Tag")))
            .child(div().w(px(68.)))
            .into_any_element()
    }

    /// One table row: Name | Date | Duration | Tag | menu button.
    fn meeting_row(
        &self,
        meeting: &store::Meeting,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        serial: usize,
        run_first: bool,
        run_last: bool,
        run_len: usize,
    ) -> gpui_kit::AnyElement {
        let mid = meeting.id;
        let is_live = self.recording && self.current_meeting == Some(mid);
        let dur_secs = if is_live {
            self.display_elapsed().as_secs()
        } else {
            meeting.duration_secs.max(0) as u64
        };
        let secs = self.display_elapsed().as_secs();
        let (date_text, time_text) = Self::meeting_when_parts(&meeting.started_at);

        let title_cell: gpui_kit::AnyElement = if self.editing == Some(mid) {
            h_flex()
                .gap_2()
                .items_center()
                .w_full()
                .child(
                    div()
                        .flex_1()
                        .rounded(px(14.))
                        .border(px(1.5))
                        .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.14))
                        .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                        .px_1()
                        .ml(px(-5.5))
                        .h(px(36.))
                        .flex().items_center()
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                            if event.keystroke.key == "escape" {
                                this.cancel_rename(cx);
                                cx.stop_propagation();
                            }
                        }))
                        .child(Input::new(&self.rename_input).w_full().text_base().font_semibold().appearance(false).bordered(false).focus_bordered(false).px(px(0.)).py(px(0.))),
                )
                .child(self.rename_confirm_cancel(mid, cx))
                .into_any_element()
        } else {
            // No click handler here: the whole row opens the meeting
            // (row root on_click), so there is no dead band above or
            // below the title text where the cursor goes plain.
            div()
                .id(format!("open-title-{}", mid))
                .cursor_pointer()
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(if is_live {
                            div()
                                .size(px(8.))
                                .rounded_full()
                                .flex_shrink_0()
                                .bg(gpui_kit::hsla(
                                    0.0,
                                    0.0,
                                    1.0,
                                    if secs % 2 == 0 { 0.95 } else { 0.45 },
                                ))
                                .into_any_element()
                        } else {
                            div().into_any_element()
                        })
                        .child(
                            div()
                                .text_base()
                                .font_semibold()
                                .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
                                // Dashed zinc underline while the row
                                // is hovered. GPUI text decoration has no
                                // dashed style, so this is a dashed bottom
                                // border; the transparent base border
                                // reserves the pixel so nothing shifts.
                                .border_b_1()
                                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.0))
                                .group_hover(format!("meeting-row-{}", mid), |this| {
                                    this.border_dashed()
                                        .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.65))
                                })
                                .child(meeting.title.clone()),
                        ),
                )
                .into_any_element()
        };

        let tag_cell: gpui_kit::AnyElement = if meeting.tags.is_empty() {
            div()
                .text_sm()
                .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.35))
                .child("\u{2014}")
                .into_any_element()
        } else {
            let first = meeting.tag_details.first();
            let (first_name, first_bg, first_fg) = match first {
                Some(d) => (
                    d.name.clone(),
                    tag_tint(&d.color, 0.14),
                    tag_ink(&d.color),
                ),
                None => (
                    meeting.tags[0].clone(),
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.07),
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.75),
                ),
            };
            let mut cell = h_flex().gap_2().items_center().child(
                h_flex()
                    .gap_1()
                    .items_center()
                    .px_2()
                    .py_1()
                    .rounded_full()
                    .bg(first_bg)
                    .child(huge_icon(
                        first.map(|d| tag_icon_key(&d.icon)).unwrap_or("tag"),
                        13.,
                        first_fg,
                    ))
                    .child(
                        div()
                            .text_xs()
                            .font_medium()
                            .text_color(first_fg)
                            .child(first_name),
                    ),
            );
            if meeting.tags.len() > 1 {
                cell = cell.child(
                    div()
                        .px_2()
                        .py_1()
                        .rounded_full()
                        .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06))
                        .text_xs()
                        .font_medium()
                        .text_color(theme.muted_foreground)
                        .child(format!("+{}", meeting.tags.len() - 1)),
                );
            }
            cell.into_any_element()
        };

        // Group-select checkbox: absolutely positioned in the left
        // gutter, outside the layout flow, so the serial number and
        // title keep the exact positions they had before checkboxes
        // existed. Reveal is paint-time group hover (same mechanism
        // as the title underline), not a hover listener: listeners
        // arrive deferred and laggy, group hover reacts in-frame.
        // The row box itself extends over this gutter zone (see the
        // negative-margin note at the row root), so hovering the box
        // counts as hovering the row.
        let is_selected = self.selected_ids.contains(&mid);
        let accent = gpui_kit::hsla(0.553, 0.93, 0.48, 1.0);
        let row_group = format!("meeting-row-{}", mid);
        let checkbox_base = div()
            .absolute()
            .left(px(-20.))
            .top(px(1.))
            .size(px(18.))
            .flex_shrink_0()
            .rounded(px(7.))
            .border_1()
            .border_color(if is_selected {
                accent
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.45)
            })
            .bg(if is_selected {
                accent
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
            })
            .flex()
            .items_center()
            .justify_center()
            .cursor_pointer()
            ;
        let checkbox_base = if is_selected {
            checkbox_base
        } else {
            checkbox_base.invisible()
        };
        let checkbox_el: gpui_kit::AnyElement = checkbox_base
            .id(format!("row-check-{}", mid))
            .group(row_group.clone())
            .group_hover(row_group, |this| this.visible())
            .hover(move |this| {
                this.bg(if is_selected {
                    gpui_kit::hsla(0.553, 0.93, 0.42, 1.0)
                } else {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.10)
                })
            })
            .on_click(cx.listener(move |this, _, _, cx| {
                this.toggle_select(mid, cx);
                cx.stop_propagation();
            }))
            .child(if is_selected {
                huge_icon("check", 13., gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
            } else {
                div().into_any_element()
            })
            .into_any_element();

        // Row actions live in the row itself: export as Markdown and
        // delete. Open is the title click and rename lives in the
        // transcript view, so no menu is needed.
        let icon_color = gpui_kit::hsla(0.0, 0.0, 1.0, 0.62);
        // The download glyph turns green on hover, mirroring the
        // trash glyph's rose (state-driven, because a parent hover
        // style cannot recolor the svg child). The live meeting's
        // row export is disabled until recording stops.
        let row_export_disabled = self.recording && self.current_meeting == Some(mid);
        let export_color = if row_export_disabled {
            gpui_kit::hsla(0.0, 0.0, 1.0, 0.35)
        } else if self.hovered_export == Some(mid) {
            gpui_kit::hsla(0.394, 0.77, 0.62, 1.0)
        } else {
            icon_color
        };
        // The trash glyph itself turns rose on hover (state-driven,
        // because a parent hover style cannot recolor the svg child).
        let trash_color = if self.hovered_delete == Some(mid) {
            gpui_kit::hsla(0.972, 0.89, 0.68, 1.0)
        } else {
            icon_color
        };
        let actions = h_flex()
            .gap_1()
            .items_center()
            .child(
                div()
                    .id(format!("row-export-{}", mid))
                    .size(px(36.))
                    .mx(px(-2.))
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor(if row_export_disabled {
                        gpui::CursorStyle::OperationNotAllowed
                    } else {
                        gpui::CursorStyle::PointingHand
                    })
                    .hover(move |this| {
                        if !row_export_disabled {
                            this.bg(gpui_kit::hsla(0.394, 0.77, 0.60, 0.14))
                        } else {
                            this
                        }
                    })
                    .on_hover(cx.listener(move |this, hovered, _, cx| {
                        let want = if *hovered { Some(mid) } else { None };
                        if this.hovered_export != want {
                            this.hovered_export = want;
                            cx.notify();
                        }
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if !row_export_disabled {
                            this.export_meeting(mid, cx);
                        }
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("download", 16., export_color)),
            )
            .child(
                div()
                    .id(format!("row-delete-{}", mid))
                    .size(px(36.))
                    .mx(px(-2.))
                    .rounded_full()
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.85, 0.60, 0.14)))
                    .on_hover(cx.listener(move |this, hovered, _, cx| {
                        let want = if *hovered { Some(mid) } else { None };
                        if this.hovered_delete != want {
                            this.hovered_delete = want;
                            cx.notify();
                        }
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.ask_delete_meeting(mid, cx);
                        cx.stop_propagation();
                    }))
                    .child(huge_icon("trash", 16., trash_color)),
            );

        // Corner radii: unselected rows use the same uniform 16px
        // rounding as a single selected row. Selected rows in a
        // consecutive run form one
        // block — only the block's outer corners are rounded, inner
        // corners square — and the radius grows gently with the run
        // length (16px alone, about 20px for two rows, 24px for
        // three, capped at 26px) so a tall block keeps some extra
        // perceived roundness without ballooning.
        let (sel_corner_tl, sel_corner_tr, sel_corner_bl, sel_corner_br) = if is_selected {
            let r = (16.0 * (run_len.max(1) as f32).powf(0.35)).min(26.0);
            let top = if run_first { r } else { 0.0 };
            let bottom = if run_last { r } else { 0.0 };
            (top, top, bottom, bottom)
        } else {
            (16.0, 16.0, 16.0, 16.0)
        };

        div()
            .id(format!("row-{}", mid))
            .flex()
            .flex_col()
            .gap_1()
            // The row box extends 32px into the left gutter via a
            // negative margin, compensated by padding, so the gutter
            // checkbox is logically *inside* the row (hovering it
            // keeps the row hovered) while the serial, title and
            // every column stay at their original x. Without this,
            // leaving the row bounds drops the hover and the
            // checkbox vanishes before it can be clicked.
            .ml(px(-32.))
            .pl(px(36.))
            .pr(px(4.))
            .py_2()
            .border_b_1()
            .border_color(if is_selected && !run_last {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
            })
            .rounded_tl(px(sel_corner_tl))
            .rounded_tr(px(sel_corner_tr))
            .rounded_bl(px(sel_corner_bl))
            .rounded_br(px(sel_corner_br))
            .group(format!("meeting-row-{}", mid))
            .bg(if is_selected {
                gpui_kit::hsla(0.553, 0.93, 0.48, 0.08)
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)
            })
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| {
                if this.editing != Some(mid) {
                    this.open_meeting(mid, cx);
                }
            }))
            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.03)))
            .child(
                h_flex()
                    .gap_9()
                    .items_center()
                    .w_full()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .flex_1()
                            .child(
                                div()
                                    .relative()
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .w(px(28.))
                                            .text_right()
                                            .text_sm()
                                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.52))
                                            .child(serial.to_string()),
                                    )
                                    .child(checkbox_el),
                            )
                            .child(div().flex_1().child(title_cell)),
                    )
                    .child(
                        div()
                            .w(px(110.))
                            .text_sm()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.52))
                            .child(date_text),
                    )
                    .child(
                        div()
                            .w(px(72.))
                            .text_sm()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.52))
                            .child(time_text),
                    )
                    .child(
                        div()
                            .w(px(88.))
                            .text_center()
                            .text_sm()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.52))
                            .child(fmt_elapsed(Duration::from_secs(dur_secs))),
                    )
                    .child(div().w(px(200.)).child(tag_cell))
                    .child(actions),
            )
            .into_any_element()
    }

    /// Scrollable transcript panel (segment rendering carried over
    /// from the old main pane; tentative streaming rows have
    /// negative ids and render muted).
    /// Stable storage slug for a stored speaker label.
    fn speaker_slug(speaker: &str) -> String {
        let slug: String = speaker
            .to_lowercase()
            .chars()
            .map(|c| if c.is_alphanumeric() { c } else { '-' })
            .collect();
        let slug = slug.trim_matches('-');
        if slug.is_empty() {
            "speaker".to_string()
        } else {
            slug.to_string()
        }
    }

    /// Display label for a segment speaker in meeting `mid`:
    /// "You" stays, a per-speaker custom name wins, otherwise
    /// the stored label (Others / Speaker N).
    fn display_speaker(&self, mid: i64, speaker: &str) -> String {
        if speaker == "You" {
            return "You".to_string();
        }
        match self
            .speaker_names
            .get(&(mid, Self::speaker_slug(speaker)))
        {
            Some(custom) => custom.clone(),
            None => speaker.to_string(),
        }
    }

    /// Load every custom speaker name/picture saved for a meeting.
    fn load_speaker_customs(&mut self, mid: i64) {
        let Ok(conn) = store::open() else { return };
        for (key, value) in store::settings_with_prefix(&conn, &format!("spk-name-{mid}-")) {
            if value.trim().is_empty() {
                continue;
            }
            if let Some(slug) = key.strip_prefix(&format!("spk-name-{mid}-")) {
                self.speaker_names
                    .insert((mid, slug.to_string()), value.trim().to_string());
            }
        }
        for (key, value) in store::settings_with_prefix(&conn, &format!("spk-avatar-{mid}-")) {
            if value.trim().is_empty() {
                continue;
            }
            if let Some(slug) = key.strip_prefix(&format!("spk-avatar-{mid}-")) {
                self.speaker_avatars
                    .insert((mid, slug.to_string()), value.trim().to_string());
            }
        }
    }

    /// Load every saved per-segment format from app_settings
    /// (`segfmt-<seg_id>`). Segment ids are globally unique, so the
    /// whole in-memory map is replaced.
    fn load_seg_formats(&mut self) {
        let Ok(conn) = store::open() else { return };
        self.seg_formats.clear();
        for (key, value) in store::settings_with_prefix(&conn, "segfmt-") {
            let Some(rest) = key.strip_prefix("segfmt-") else {
                continue;
            };
            let Ok(seg_id) = rest.trim().parse::<i64>() else {
                continue;
            };
            let fmt = store::SegFmt::from_setting_value(&value);
            if !fmt.is_default() {
                self.seg_formats.insert(seg_id, fmt);
            }
        }
    }

    /// Persist one segment's format from memory. An empty value
    /// (no entry, or a default format) removes the setting key and
    /// any in-memory entry.
    fn persist_seg_format(&mut self, seg_id: i64) {
        let value = self
            .seg_formats
            .get(&seg_id)
            .map(|f| f.to_setting_value())
            .unwrap_or_default();
        if value.is_empty() {
            self.seg_formats.remove(&seg_id);
        }
        if let Ok(conn) = store::open() {
            let _ = store::set_setting(&conn, &format!("segfmt-{seg_id}"), &value);
        }
    }

    /// Byte index in `text` nearest window point `pos`, via the
    /// segment's last painted `TextLayout` (which already accounts
    /// for wrapped lines). `index_for_position` takes window
    /// coordinates and returns the index in both Ok and Err forms.
    fn seg_index_for_position(
        &self,
        seg_id: i64,
        pos: Point<Pixels>,
        text: &str,
    ) -> usize {
        let layout = self.seg_text_layouts.borrow().get(&seg_id).cloned();
        let Some(layout) = layout else {
            return 0;
        };
        let idx = match layout.index_for_position(pos) {
            Ok(i) | Err(i) => i,
        };
        let mut idx = idx.min(text.len());
        while idx > 0 && !text.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    /// Overlay rects (x, y, w, h relative to the segment text
    /// wrapper) covering byte range `start..end`, one per wrapped
    /// sub-line. Uses the stored layout: `position_for_index`
    /// returns window coordinates, and wrap boundaries give each
    /// sub-line's byte range.
    fn seg_selection_rects(
        &self,
        seg_id: i64,
        start: usize,
        end: usize,
    ) -> Vec<(f32, f32, f32, f32)> {
        let layout = self.seg_text_layouts.borrow().get(&seg_id).cloned();
        let Some(layout) = layout else {
            return Vec::new();
        };
        let origin = self
            .seg_text_bounds
            .borrow()
            .get(&seg_id)
            .map(|b| b.origin)
            .unwrap_or_else(|| layout.bounds().origin);
        self.seg_selection_rects_in(&layout, origin, start, end)
    }

    /// Rects from an explicitly measured layout. Render-time
    /// callers must pass the PREVIOUS frame's layout: the layout
    /// stored during the current render is unmeasured until paint,
    /// and bounds()/line_height() panic on an unmeasured layout.
    fn seg_selection_rects_in(
        &self,
        layout: &TextLayout,
        origin: Point<Pixels>,
        start: usize,
        end: usize,
    ) -> Vec<(f32, f32, f32, f32)> {
        let line_height = f32::from(layout.line_height());
        let mut rects = Vec::new();
        let mut global_start = 0usize;
        let mut y_cursor = 0.0f32;
        for line in layout.line_layouts() {
            let line_len = line.len();
            let mut sub_bounds: Vec<usize> = line
                .wrap_boundaries()
                .iter()
                .map(|b| line.runs()[b.run_ix].glyphs[b.glyph_ix].index)
                .collect();
            sub_bounds.push(line_len);
            let mut sub_start = 0usize;
            for sub_end in sub_bounds {
                let ls = global_start + sub_start;
                let le = global_start + sub_end;
                let a = start.max(ls);
                let b = end.min(le);
                if a < b {
                    let x_a = if a == ls {
                        0.0
                    } else {
                        layout
                            .position_for_index(a)
                            .map(|p| f32::from(p.x - origin.x))
                            .unwrap_or(0.0)
                    };
                    let x_b = layout
                        .position_for_index(b)
                        .map(|p| f32::from(p.x - origin.x))
                        .unwrap_or(x_a);
                    // `position_for_index` at a wrap boundary reports
                    // the previous sub-line's end; that is exactly
                    // this sub-line's end x when b == le, but when
                    // b is the global text end it is also correct.
                    rects.push((x_a, y_cursor, (x_b - x_a).max(0.0), line_height));
                }
                sub_start = sub_end;
                y_cursor += line_height;
            }
            global_start += line_len + 1;
        }
        rects
    }

    /// Extend the in-progress drag to window point `pos` (no-op when
    /// no drag is active). Returns true when state changed.
    fn seg_drag_extend(&mut self, pos: Point<Pixels>) -> bool {
        let Some(drag) = &self.drag_sel else {
            return false;
        };
        let seg_id = drag.seg_id;
        let text = self
            .segments
            .iter()
            .find(|s| s.id == seg_id)
            .map(|s| s.text.clone())
            .unwrap_or_default();
        let idx = self.seg_index_for_position(seg_id, pos, &text);
        let anchor = self.drag_sel.as_ref().unwrap().anchor;
        if self.drag_sel.as_ref().unwrap().current == idx {
            return false;
        }
        let (s, e) = (anchor.min(idx), anchor.max(idx));
        let rects = if s < e {
            self.seg_selection_rects(seg_id, s, e)
        } else {
            Vec::new()
        };
        let drag = self.drag_sel.as_mut().unwrap();
        drag.current = idx;
        drag.rects = rects;
        true
    }

    /// Select a byte range in a segment and show its capsule.
    fn select_seg_range(
        &mut self,
        seg_id: i64,
        s: usize,
        e: usize,
        rects: Vec<(f32, f32, f32, f32)>,
    ) {
        if s >= e {
            return;
        }
        // Capsule left relative to the row: wrapper origin plus the
        // selection-start x, minus the row origin, clamped inside.
        let capsule_left = (|| {
            let text_bounds = *self.seg_text_bounds.borrow().get(&seg_id)?;
            let row_bounds = *self.seg_row_bounds.borrow().get(&seg_id)?;
            let start_x = rects.first().map(|r| r.0).unwrap_or(0.0);
            let left = f32::from(text_bounds.origin.x - row_bounds.origin.x) + start_x;
            Some(left.clamp(8.0, (f32::from(row_bounds.size.width) - 240.0).max(8.0)))
        })();
        self.selected_segment = Some(seg_id);
        self.sel_range = Some(SegRangeSel {
            seg_id,
            start: s,
            end: e,
            rects,
            capsule_left,
        });
        self.seg_click_suppress = true;
    }

    /// Word byte range around `idx` for double-click selection:
    /// alphanumeric runs (plus underscore and apostrophe), a single
    /// punctuation char, or nothing on whitespace.
    fn word_range_at(text: &str, idx: usize) -> Option<(usize, usize)> {
        fn is_word(c: char) -> bool {
            c.is_alphanumeric() || c == '_' || c == '\''
        }
        let mut probe = idx.min(text.len());
        if probe >= text.len() {
            probe = text.char_indices().last().map(|(i, _)| i)?;
        }
        let ch = text[probe..].chars().next()?;
        if is_word(ch) {
            let mut s = probe;
            while s > 0 {
                let prev = text[..s].chars().next_back().unwrap();
                if !is_word(prev) {
                    break;
                }
                s -= prev.len_utf8();
            }
            let mut e = probe + ch.len_utf8();
            while e < text.len() {
                let c = text[e..].chars().next().unwrap();
                if !is_word(c) {
                    break;
                }
                e += c.len_utf8();
            }
            Some((s, e))
        } else if !ch.is_whitespace() {
            Some((probe, probe + ch.len_utf8()))
        } else {
            None
        }
    }

    /// Finalise the in-progress drag on mouse-up. A non-empty range
    /// becomes the capsule target. An empty drag (plain click)
    /// clears the selection and swallows the click, so it cannot
    /// fall through to the row handler's whole-line toggle.
    fn seg_drag_finish(&mut self) {
        let Some(drag) = self.drag_sel.take() else {
            return;
        };
        let (s, e) = (
            drag.anchor.min(drag.current),
            drag.anchor.max(drag.current),
        );
        if s >= e {
            self.selected_segment = None;
            self.sel_range = None;
            self.seg_click_suppress = true;
            return;
        }
        let rects = if drag.rects.is_empty() {
            self.seg_selection_rects(drag.seg_id, s, e)
        } else {
            drag.rects
        };
        self.select_seg_range(drag.seg_id, s, e, rects);
    }

    /// Clear transcript selection state (whole-line and range).
    fn clear_seg_selection(&mut self) {
        self.selected_segment = None;
        self.sel_range = None;
        self.drag_sel = None;
    }

    /// Avatar for a non-You speaker: assigned preset picture when
    /// one is saved for this meeting, else an initials circle.
    fn speaker_avatar(
        &self,
        mid: i64,
        speaker: &str,
        label: &str,
        size: f32,
    ) -> gpui_kit::AnyElement {
        let preset = self
            .speaker_avatars
            .get(&(mid, Self::speaker_slug(speaker)))
            .cloned();
        Self::avatar_circle(
            size,
            None,
            preset.as_deref(),
            &Self::initials_of(label),
        )
    }

    /// Open the per-speaker editor (name + picture) for one
    /// stored speaker label in this meeting.
    fn start_speaker_edit(
        &mut self,
        mid: i64,
        speaker: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.load_speaker_customs(mid);
        let slug = Self::speaker_slug(speaker);
        self.editing_speaker = Some(speaker.to_string());
        self.speaker_edit_avatar = self.speaker_avatars.get(&(mid, slug)).cloned();
        let current = self.display_speaker(mid, speaker);
        self.other_name_input.update(cx, |state, cx| {
            state.set_value(current, window, cx);
            state.select_all(window, cx);
        });
        let handle = self.other_name_input.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    /// Abandon the speaker editor without saving.
    fn cancel_speaker_edit(&mut self, cx: &mut Context<Self>) {
        self.editing_speaker = None;
        self.speaker_edit_avatar = None;
        cx.notify();
    }

    /// Persist the speaker editor: custom name (cleared when it
    /// matches the stored default label) and preset picture
    /// (cleared back to initials when none staged).
    fn commit_speaker_edit(&mut self, mid: i64, cx: &mut Context<Self>) {
        let Some(stored) = self.editing_speaker.clone() else {
            return;
        };
        let name = self.other_name_input.read(cx).value().trim().to_string();
        self.editing_speaker = None;
        if name.is_empty() {
            self.speaker_edit_avatar = None;
            cx.notify();
            return;
        }
        let slug = Self::speaker_slug(&stored);
        if let Ok(conn) = store::open() {
            if name.eq_ignore_ascii_case(&stored) {
                self.speaker_names.remove(&(mid, slug.clone()));
                let _ = store::set_setting(&conn, &format!("spk-name-{mid}-{slug}"), "");
            } else {
                self.speaker_names.insert((mid, slug.clone()), name.clone());
                let _ = store::set_setting(&conn, &format!("spk-name-{mid}-{slug}"), &name);
            }
            match &self.speaker_edit_avatar {
                Some(preset) => {
                    self.speaker_avatars.insert((mid, slug.clone()), preset.clone());
                    let _ =
                        store::set_setting(&conn, &format!("spk-avatar-{mid}-{slug}"), preset);
                }
                None => {
                    self.speaker_avatars.remove(&(mid, slug.clone()));
                    let _ = store::set_setting(&conn, &format!("spk-avatar-{mid}-{slug}"), "");
                }
            }
        }
        self.speaker_edit_avatar = None;
        cx.notify();
    }

    /// Participants row under the meeting meta line: You plus
    /// each detected other speaker (appearance order). Clicking
    /// another speaker opens its name/picture editor popover.
    fn participants_row(
        &self,
        mid: i64,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let muted = cx.theme().muted_foreground;
        let mut row = h_flex().gap_2().items_center().flex_wrap().w_full();
        row = row.child(
            h_flex()
                .gap_2()
                .items_center()
                .flex_shrink_0()
                .child(self.profile_avatar(24.))
                .child(
                    div()
                        .text_sm()
                        .font_medium()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                        .child("You"),
                ),
        );
        let mut seen: Vec<String> = Vec::new();
        for seg in &self.segments {
            if seg.speaker != "You" && !seen.contains(&seg.speaker) {
                seen.push(seg.speaker.clone());
            }
        }
        for spk in &seen {
            let label = self.display_speaker(mid, spk);
            let avatar = self.speaker_avatar(mid, spk, &label, 24.);
            let slug = Self::speaker_slug(spk);
            let spk_owned = spk.clone();
            row = row.child(
                div()
                    .relative()
                    .flex_shrink_0()
                    .child(
                        h_flex()
                            .id(format!("spk-open-{mid}-{slug}"))
                            .gap_2()
                            .items_center()
                            .h(px(32.))
                            .px_1()
                            .rounded_full()
                            .cursor_pointer()
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.start_speaker_edit(mid, &spk_owned, window, cx);
                                cx.stop_propagation();
                            }))
                            .child(avatar)
                            .child(
                                div()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                    .child(label),
                            )
                            .child(huge_icon("pencil", 11., muted)),
                    )
                    .child(if self.editing_speaker.as_deref() == Some(spk.as_str()) {
                        self.speaker_editor(mid, spk, window, cx)
                    } else {
                        div().into_any_element()
                    }),
            );
        }
        row.into_any_element()
    }

    /// Per-speaker editor popover: staged name input with a live
    /// avatar preview, the bundled preset pictures plus an
    /// initials option, and Cancel/Save. Anchored under the
    /// speaker chip; painted through the deferred pass.
    fn speaker_editor(
        &self,
        mid: i64,
        stored: &str,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let muted = cx.theme().muted_foreground;
        let wht = |a: f32| gpui_kit::hsla(0.0, 0.0, 1.0, a);
        let staged_name = self.other_name_input.read(cx).value().trim().to_string();
        let staged_label = if staged_name.is_empty() {
            stored.to_string()
        } else {
            staged_name.clone()
        };
        let staged_initials = Self::initials_of(&staged_label);
        let preview = Self::avatar_circle(
            40.,
            None,
            self.speaker_edit_avatar.as_deref(),
            &staged_initials,
        );
        let input_focused = self
            .other_name_input
            .read(cx)
            .focus_handle(cx)
            .is_focused(window);

        let mut grid = h_flex().gap_2().flex_wrap().w_full();
        let initials_selected = self.speaker_edit_avatar.is_none();
        grid = grid.child(
            div()
                .id("spk-av-initials")
                .size(px(40.))
                .flex_shrink_0()
                .rounded_full()
                .border(if initials_selected { px(2.) } else { px(1.) })
                .border_color(if initials_selected {
                    wht(0.90)
                } else {
                    wht(0.0)
                })
                .bg(gpui_kit::hsla(0.0, 0.0, 0.25, 1.0))
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.speaker_edit_avatar = None;
                    cx.notify();
                    cx.stop_propagation();
                }))
                .child(
                    div()
                        .text_sm()
                        .font_semibold()
                        .text_color(wht(0.9))
                        .child(staged_initials.clone()),
                ),
        );
        for (key, _path) in BUNDLED_AVATARS {
            let selected = self.speaker_edit_avatar.as_deref() == Some(key);
            let key_owned = key.to_string();
            grid = grid.child(
                div()
                    .id(format!("spk-av-{key}"))
                    .size(px(40.))
                    .flex_shrink_0()
                    .rounded_full()
                    .overflow_hidden()
                    .border(if selected { px(2.) } else { px(1.) })
                    .border_color(if selected { wht(0.90) } else { wht(0.0) })
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.speaker_edit_avatar = Some(key_owned.clone());
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    // Nested circle: size the inner avatar_circle
                    // to this cell's content box (40 - 2*border),
                    // or the fixed 40px child overflows the clip.
                    .child(Self::avatar_circle(
                        if selected { 36. } else { 38. },
                        None,
                        Some(key),
                        "",
                    )),
            );
        }

        let panel = v_flex()
            .gap_3()
            .w(px(280.))
            .p_3()
            .rounded(px(16.))
            .border_1()
            .border_color(wht(0.09))
            .bg(gpui_kit::hsla(0.0, 0.0, 0.11, 1.0))
            .shadow_lg()
            .occlude()
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .w_full()
                    .child(preview)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .h(px(36.))
                            .px_3()
                            .rounded(px(12.))
                            .border_1()
                            .border_color(if input_focused {
                                wht(0.38)
                            } else {
                                wht(0.12)
                            })
                            .bg(wht(0.04))
                            .flex()
                            .items_center()
                            .track_focus(&self.other_name_input.read(cx).focus_handle(cx))
                            .on_key_down(cx.listener(
                                move |this, event: &KeyDownEvent, _, cx| {
                                    if event.keystroke.key == "escape" {
                                        this.cancel_speaker_edit(cx);
                                        cx.stop_propagation();
                                    } else if event.keystroke.key == "enter" {
                                        this.commit_speaker_edit(mid, cx);
                                        cx.stop_propagation();
                                    }
                                },
                            ))
                            .child(
                                Input::new(&self.other_name_input)
                                    .w_full()
                                    .text_sm()
                                    .appearance(false)
                                    .bordered(false)
                                    .focus_bordered(false)
                                    .px(px(0.))
                                    .py(px(0.)),
                            ),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(muted)
                    .child("Picture"),
            )
            .child(grid)
            .child(
                h_flex()
                    .justify_end()
                    .gap_2()
                    .w_full()
                    .child(
                        div()
                            .id("spk-edit-cancel")
                            .h(px(32.))
                            .px_3()
                            .rounded_full()
                            .border_1()
                            .border_color(wht(0.12))
                            .bg(wht(0.04))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .text_xs()
                            .font_medium()
                            .text_color(wht(0.88))
                            .hover(|this| this.bg(wht(0.07)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.cancel_speaker_edit(cx);
                                cx.stop_propagation();
                            }))
                            .child("Cancel"),
                    )
                    .child(
                        div()
                            .id("spk-edit-save")
                            .h(px(32.))
                            .px_4()
                            .gap_1()
                            .rounded_full()
                            .bg(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .text_xs()
                            .font_semibold()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 0.10, 1.0))
                            .hover(|this| this.bg(wht(1.0)))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.commit_speaker_edit(mid, cx);
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "check",
                                14.,
                                gpui_kit::hsla(0.0, 0.0, 0.10, 1.0),
                            ))
                            .child("Save"),
                    ),
            );

        deferred(
            div()
                .absolute()
                .top(px(38.))
                .left_0()
                .child(panel),
        )
        .into_any_element()
    }


    fn transcript_panel(
        &self,
        meeting_id: Option<i64>,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        base_time: Option<chrono::NaiveDateTime>,
    ) -> gpui_kit::AnyElement {
        let mut transcript_body = v_flex().gap_1().w_full();
        if self.segments.is_empty() {
            let (head, sub) = if self.recording {
                (
                    "Listening",
                    "Speak, or play the call audio. Finished sentences appear here.",
                )
            } else {
                (
                    "No transcript yet",
                    "Start a meeting and speech will appear here, segment by segment.",
                )
            };
            transcript_body = transcript_body.child(
                v_flex()
                    .items_center()
                    .gap_3()
                    .w_full()
                    .px_6()
                    .py_8()
                    .child(div().text_base().font_medium().child(head))
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(sub),
                    ),
            );
        } else {
            let total = self.segments.len();
            let showing_live = self.showing_live;
            let mut prev_speaker: Option<String> = None;
            for (idx, seg) in self.segments.iter().enumerate() {
                let you = seg.speaker == "You";
                // Grouped by speaker: a change of speaker opens a
                // wider gap above this segment; same-speaker lines
                // stay tight (chat pattern).
                let speaker_gap = match &prev_speaker {
                    Some(p) if *p == seg.speaker => 0.0,
                    Some(_) => 10.0,
                    None => 0.0,
                };
                prev_speaker = Some(seg.speaker.clone());
                let highlighted = showing_live && self.recording && idx + 1 == total;
                let tentative = seg.id < 0;
                let ts = base_time
                    .map(|b| {
                        (b + chrono::Duration::seconds(seg.start_secs as i64))
                            .format("%I:%M:%S %p")
                            .to_string()
                    })
                    .unwrap_or_else(|| {
                        fmt_elapsed(Duration::from_secs_f64(seg.start_secs.max(0.0)))
                    });
                let fmt = self
                    .seg_formats
                    .get(&seg.id)
                    .cloned()
                    .unwrap_or_default();
                let seg_id = seg.id;
                let seg_is_selected = seg.id > 0 && self.selected_segment == Some(seg.id);
                // Range-selected (dragged) segments keep normal
                // colours plus the overlay; only a whole-line
                // selection gets the solid white block.
                let range_sel = self
                    .sel_range
                    .as_ref()
                    .filter(|r| r.seg_id == seg_id);
                let drag_here = self
                    .drag_sel
                    .as_ref()
                    .filter(|d| d.seg_id == seg_id && d.anchor != d.current);
                let whole_selected =
                    seg_is_selected && range_sel.is_none() && drag_here.is_none();
                // The header (avatar, name, timestamp) never
                // takes the selection colours; a whole-line
                // selection paints white behind the text only.
                let name_fg = if you {
                    gpui_kit::hsla(0.0, 0.0, 0.92, 1.0)
                } else {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.72)
                };
                let row_bg = if highlighted {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
                } else {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)
                };
                // StyledText runs from the atomic v2 spans: bold and
                // italic via HighlightStyle, highlight tint (alpha
                // 0.16) via background_color. On a whole-line
                // selection the tint is dropped so the solid white
                // block keeps today's look.
                let hl_bg = |key: &str| -> Option<gpui_kit::Hsla> {
                    if whole_selected {
                        return None;
                    }
                    Some(match key {
                        "amber" => gpui_kit::hsla(0.10, 0.95, 0.58, 0.34),
                        "rose" => gpui_kit::hsla(0.966, 0.89, 0.64, 0.34),
                        "sky" => gpui_kit::hsla(0.553, 0.93, 0.55, 0.36),
                        "green" => gpui_kit::hsla(0.395, 0.72, 0.50, 0.34),
                        _ => return None,
                    })
                };
                // Selected text is tube blue over the white
                // selection ground (painted behind the text): the
                // inverse of the old blue ground / white glyphs.
                let live_sel_range = if let Some(d) = drag_here {
                    let s = d.anchor.min(d.current);
                    let e = d.anchor.max(d.current);
                    if s < e { Some(s..e) } else { None }
                } else {
                    range_sel.and_then(|r| {
                        if r.start < r.end {
                            Some(r.start..r.end)
                        } else {
                            None
                        }
                    })
                };
                // Merge fmt spans + selection range into sorted,
                // non-overlapping atomic intervals. GPUI walks
                // highlight ranges in order, so an appended
                // out-of-order selection run would shift every
                // following style onto the wrong bytes.
                let styled_spans = fmt.styled_spans(seg.text.len());
                let mut points: Vec<usize> = vec![0, seg.text.len()];
                for s in &styled_spans {
                    points.push(s.start);
                    points.push(s.end);
                }
                if let Some(r) = &live_sel_range {
                    points.push(r.start);
                    points.push(r.end);
                }
                points.sort();
                points.dedup();
                let mut highlights: Vec<(std::ops::Range<usize>, HighlightStyle)> = Vec::new();
                for w in points.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    if a >= b {
                        continue;
                    }
                    let span = styled_spans.iter().find(|s| s.start <= a && a < s.end);
                    let in_sel = live_sel_range
                        .as_ref()
                        .is_some_and(|r| a >= r.start && a < r.end);
                    highlights.push((
                        a..b,
                        HighlightStyle {
                            color: if in_sel || whole_selected {
                                Some(gpui_kit::hsla(0.553, 0.93, 0.48, 1.0))
                            } else {
                                // Highlighted text takes a light tint
                                // of its own highlight colour, so the
                                // glyphs join the colour scheme
                                // instead of staying zinc.
                                match span.and_then(|s| s.hl) {
                                    Some("amber") => {
                                        Some(gpui_kit::hsla(0.10, 0.90, 0.72, 1.0))
                                    }
                                    Some("rose") => {
                                        Some(gpui_kit::hsla(0.966, 0.89, 0.76, 1.0))
                                    }
                                    Some("sky") => {
                                        Some(gpui_kit::hsla(0.553, 0.93, 0.72, 1.0))
                                    }
                                    Some("green") => {
                                        Some(gpui_kit::hsla(0.395, 0.72, 0.68, 1.0))
                                    }
                                    _ => None,
                                }
                            },
                            font_weight: if span.map(|s| s.bold) == Some(true) {
                                Some(gpui::FontWeight::BOLD)
                            } else {
                                None
                            },
                            font_style: if span.map(|s| s.italic) == Some(true) {
                                Some(gpui::FontStyle::Italic)
                            } else {
                                None
                            },
                            ..Default::default()
                        },
                    ));
                }
                // The app font "SF Pro" is a variable font; GPUI
                // registers only its regular instance, so bold and
                // italic requests fall back to the regular face.
                // Point styled runs at "SF Pro Display", whose
                // static faces real bold/italic weights resolve to.
                let style_overrides: Vec<(std::ops::Range<usize>, SharedString)> =
                    styled_spans
                        .iter()
                        .filter(|s| s.bold || s.italic)
                        .map(|s| (s.start..s.end, SharedString::from("SF Pro Display")))
                        .collect();
                let styled_text = StyledText::new(seg.text.clone())
                    .with_highlights(highlights)
                    .with_font_family_overrides(style_overrides);
                // Previous frame's measured layout/bounds for
                // highlight rects below; the fresh layout inserted
                // here is unmeasured until paint and its bounds()
                // would panic if read during this render.
                let prev_layout = if seg_id > 0 {
                    self.seg_text_layouts.borrow().get(&seg_id).cloned()
                } else {
                    None
                };
                let prev_origin = if seg_id > 0 {
                    self.seg_text_bounds.borrow().get(&seg_id).map(|b| b.origin)
                } else {
                    None
                };
                if seg_id > 0 {
                    self.seg_text_layouts
                        .borrow_mut()
                        .insert(seg_id, styled_text.layout().clone());
                }
                let base_color = if whole_selected {
                    gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)
                } else if tentative {
                    theme.muted_foreground
                } else if highlighted {
                    gpui_kit::hsla(0.0, 0.0, 0.96, 1.0)
                } else {
                    gpui_kit::hsla(0.0, 0.0, 0.88, 1.0)
                };
                let mut seg_text_div = div()
                    .id(format!("seg-text-{seg_id}"))
                    .relative()
                    .min_w_0()
                    .w_full()
                    .text_base()
                    .line_height(px(26.))
                    .text_color(base_color)
                    .cursor(gpui::CursorStyle::IBeam);
                // Live/finalised range overlay rects (wrapper-relative).
                let overlay_rects: Vec<(f32, f32, f32, f32)> = if let Some(d) = drag_here {
                    d.rects.clone()
                } else if let Some(r) = range_sel {
                    r.rects.clone()
                } else {
                    Vec::new()
                };
                // Whole-line selection: solid white behind the
                // text only, slightly outset so glyphs do not
                // touch the edges.
                if whole_selected {
                    seg_text_div = seg_text_div.child(
                        div()
                            .absolute()
                            .left(px(-6.))
                            .right(px(-6.))
                            .top(px(-2.))
                            .bottom(px(-2.))
                            .rounded(px(6.))
                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)),
                    );
                }
                // Highlight spans as rounded rects behind the text
                // (run background colours are square-cornered).
                if !whole_selected {
                    for s in fmt.styled_spans(seg.text.len()) {
                        if let Some(c) = s.hl.as_deref().and_then(hl_bg) {
                            let rects = match (&prev_layout, prev_origin) {
                                (Some(l), Some(o)) => {
                                    self.seg_selection_rects_in(l, o, s.start, s.end)
                                }
                                _ => Vec::new(),
                            };
                            for (x, y, w, h) in rects {
                                seg_text_div = seg_text_div.child(
                                    div()
                                        .absolute()
                                        .left(px(x))
                                        .top(px(y + 2.))
                                        .w(px(w))
                                        .h(px((h - 4.).max(1.)))
                                        .rounded(px(4.))
                                        .bg(c),
                                );
                            }
                        }
                    }
                }
                for (x, y, w, h) in overlay_rects {
                    seg_text_div = seg_text_div.child(
                        div()
                            .absolute()
                            .left(px(x))
                            .top(px(y + 2.))
                            .w(px(w))
                            .h(px((h - 4.).max(1.)))
                            .rounded(px(4.))
                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)),
                    );
                }
                seg_text_div = seg_text_div.child(styled_text);
                if seg_id > 0 {
                    let text_bounds = self.seg_text_bounds.clone();
                    let seg_text_for_drag = seg.text.clone();
                    seg_text_div = seg_text_div
                        .on_prepaint(move |bounds, _, _| {
                            text_bounds.borrow_mut().insert(seg_id, bounds);
                        })
                        .on_mouse_down(
                            gpui::MouseButton::Left,
                            cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                                cx.stop_propagation();
                                let idx = this.seg_index_for_position(
                                    seg_id,
                                    event.position,
                                    &seg_text_for_drag,
                                );
                                // Standard escalation: a double
                                // click selects the word, a third
                                // click the whole line. Both swallow
                                // the click so the row handler's
                                // whole-line toggle stays out of it.
                                if event.click_count == 2 {
                                    this.seg_click_suppress = true;
                                    if let Some((s, e)) =
                                        Self::word_range_at(&seg_text_for_drag, idx)
                                    {
                                        let rects =
                                            this.seg_selection_rects(seg_id, s, e);
                                        this.select_seg_range(seg_id, s, e, rects);
                                    }
                                    return;
                                }
                                if event.click_count >= 3 {
                                    this.selected_segment = Some(seg_id);
                                    this.sel_range = None;
                                    this.seg_click_suppress = true;
                                    return;
                                }
                                this.drag_sel = Some(SegDrag {
                                    seg_id,
                                    anchor: idx,
                                    current: idx,
                                    rects: Vec::new(),
                                });
                            },
                        ))
                        .on_mouse_move(cx.listener(
                            move |this, event: &MouseMoveEvent, _, cx| {
                                if this.seg_drag_extend(event.position) {
                                    cx.stop_propagation();
                                    cx.notify();
                                }
                            },
                        ))
                        .on_mouse_up(
                            gpui::MouseButton::Left,
                            cx.listener(move |this, _: &MouseUpEvent, _, cx| {
                                cx.stop_propagation();
                                this.seg_drag_finish();
                                cx.notify();
                            }),
                        );
                }
                let row_bounds_map = self.seg_row_bounds.clone();
                let mut row = div()
                        .id(format!("seg-row-{seg_id}"))
                        .on_prepaint(move |bounds, _, _| {
                            row_bounds_map.borrow_mut().insert(seg_id, bounds);
                        })
                        .relative()
                        .w_full()
                        .mt(px(speaker_gap))
                        .px_3()
                        .py_3()
                        .rounded(px(12.))
                        .cursor(gpui::CursorStyle::IBeam)
                        .hover(move |this| {
                            this.bg(if whole_selected {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.03)
                            })
                        })
                        .bg(row_bg)
                        .child(
                            h_flex()
                                .gap_3()
                                .items_start()
                                .w_full()
                                .child(
                                    div()
                                        .id(format!("seg-avatar-{seg_id}"))
                                        .cursor(gpui::CursorStyle::Arrow)
                                        .on_mouse_down(
                                            gpui::MouseButton::Left,
                                            cx.listener(|_, _, _, cx| {
                                                cx.stop_propagation();
                                            }),
                                        )
                                        .on_click(cx.listener(|_, _, _, cx| {
                                            cx.stop_propagation();
                                        }))
                                        .child(if you {
                                    self.profile_avatar(32.)
                                } else {
                                    self.speaker_avatar(
                                        meeting_id.unwrap_or(-1),
                                        &seg.speaker,
                                        &self.display_speaker(
                                            meeting_id.unwrap_or(-1),
                                            &seg.speaker,
                                        ),
                                        32.,
                                    )
                                }))
                                .child(
                                    v_flex()
                                        .gap_1()
                                        .flex_1()
                                        .min_w_0()
                                        .child(
                                            div()
                                                .id(format!("seg-head-{seg_id}"))
                                                .cursor(gpui::CursorStyle::Arrow)
                                                .on_mouse_down(
                                                    gpui::MouseButton::Left,
                                                    cx.listener(|_, _, _, cx| {
                                                        cx.stop_propagation();
                                                    }),
                                                )
                                                .on_click(cx.listener(|_, _, _, cx| {
                                                    cx.stop_propagation();
                                                }))
                                                .child(
                                            h_flex()
                                                .gap_2()
                                                .items_center()
                                                .child(
                                                    div()
                                                        .text_sm()
                                                        .font_semibold()
                                                        .text_color(name_fg)
                                                        .child(
                                                            self.display_speaker(
                                                                meeting_id.unwrap_or(-1),
                                                                &seg.speaker,
                                                            ),
                                                        ),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(theme.muted_foreground)
                                                        .child(ts),
                                                )
                                                .child(div().flex_1())
                                                .child(if highlighted {
                                                    h_flex()
                                                        .gap_1()
                                                        .items_center()
                                                        .child(
                                                            div()
                                                                .size(px(6.))
                                                                .rounded_full()
                                                                .bg(gpui_kit::hsla(
                                                                    0.99, 0.72, 0.55, 1.0,
                                                                )),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_xs()
                                                                .font_medium()
                                                                .text_color(
                                                                    theme.muted_foreground,
                                                                )
                                                                .child("Live"),
                                                        )
                                                        .into_any_element()
                                                } else {
                                                    div().into_any_element()
                                                }),
                                                ),
                                        )
                                        .child(seg_text_div),
                                ),
                        );
                if seg_id > 0 {
                    row = row.on_click(cx.listener(move |this, _, _, cx| {
                        // Regression fix: stop the click bubbling to
                        // the transcript-scroll handler, which would
                        // clear this selection in the same click.
                        cx.stop_propagation();
                        if this.seg_click_suppress {
                            // A drag already finalised on mouse-up;
                            // the click ending that press is a no-op.
                            this.seg_click_suppress = false;
                            cx.notify();
                            return;
                        }
                        if this.selected_segment == Some(seg_id)
                            && this
                                .sel_range
                                .as_ref()
                                .is_some_and(|r| r.seg_id == seg_id)
                        {
                            // Plain click on a range-selected line
                            // widens to a whole-line selection.
                            this.sel_range = None;
                        } else if this.selected_segment == Some(seg_id) {
                            this.selected_segment = None;
                            this.sel_range = None;
                        } else {
                            this.selected_segment = Some(seg_id);
                            this.sel_range = None;
                        }
                        cx.notify();
                    }));
                }
                if seg_is_selected {
                    let wht = |a: f32| gpui_kit::hsla(0.0, 0.0, 1.0, a);
                    // Capsule target: the dragged range, else the
                    // whole segment. Button states reflect whether
                    // every byte in the target already has the flag.
                    let seg_text_len = seg.text.len();
                    let target_range: (usize, usize) = range_sel
                        .map(|r| (r.start, r.end))
                        .unwrap_or((0, seg_text_len));
                    let fmt_state = fmt.range_state(seg_text_len, target_range);
                    let bold_active = fmt_state.all_bold;
                    let italic_active = fmt_state.all_italic;
                    let hl_active = fmt_state.hl.flatten();
                    let mut pill = h_flex()
                        .gap_2()
                        .items_center()
                        .p_1()
                        .rounded_full()
                        .border_1()
                        .border_color(wht(0.09))
                        .bg(gpui_kit::hsla(0.0, 0.0, 0.13, 1.0))
                        .shadow_lg()
                        .occlude()
                        .child(
                            div()
                                .id("seg-fmt-bold")
                                .w(px(30.))
                                .h(px(30.))
                                .rounded_full()
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .bg(if bold_active { wht(0.14) } else { wht(0.0) })
                                .hover(|this| this.bg(wht(0.07)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    {
                                        let entry =
                                            this.seg_formats.entry(seg_id).or_default();
                                        entry.toggle_bold(seg_text_len, target_range);
                                    }
                                    this.persist_seg_format(seg_id);
                                    this.sel_range = None;
                                    this.selected_segment = None;
                                    cx.notify();
                                }))
                                .child(
                                    div()
                                        .text_base()
                                        .font_family("SF Pro Display")
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(if bold_active {
                                            wht(0.95)
                                        } else {
                                            wht(0.75)
                                        })
                                        .child("B"),
                                ),
                        )
                        .child(
                            // ml -8: B and I circles touch, so the
                            // glyphs (centred in 30px buttons) sit
                            // closer; the pill-wide gap_2 stays
                            // around the dots and dividers.
                            div()
                                .id("seg-fmt-italic")
                                .ml(px(-8.))
                                .w(px(30.))
                                .h(px(30.))
                                .rounded_full()
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .bg(if italic_active { wht(0.14) } else { wht(0.0) })
                                .hover(|this| this.bg(wht(0.07)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    {
                                        let entry =
                                            this.seg_formats.entry(seg_id).or_default();
                                        entry.toggle_italic(seg_text_len, target_range);
                                    }
                                    this.persist_seg_format(seg_id);
                                    this.sel_range = None;
                                    this.selected_segment = None;
                                    cx.notify();
                                }))
                                .child(
                                    // Serif italic I: the capital I in
                                    // DejaVu Serif Italic carries the
                                    // top/bottom bars; the sans italic
                                    // I is a bare slanted stem that
                                    // reads as a slash divider.
                                    div()
                                        .text_base()
                                        .font_family("DejaVu Serif")
                                        .italic()
                                        .text_color(if italic_active {
                                            wht(0.95)
                                        } else {
                                            wht(0.75)
                                        })
                                        .child("I"),
                                ),
                        )
                        .child(div().w(px(1.)).h(px(16.)).bg(wht(0.10)));
                    for (key, solid) in [
                        ("amber", gpui_kit::hsla(0.10, 0.95, 0.55, 1.0)),
                        ("rose", gpui_kit::hsla(0.966, 0.89, 0.60, 1.0)),
                        ("sky", gpui_kit::hsla(0.553, 0.93, 0.48, 1.0)),
                        ("green", gpui_kit::hsla(0.395, 0.72, 0.45, 1.0)),
                    ] {
                        let dot_active = hl_active == Some(key);
                        let soft_bg = gpui::Hsla {
                            a: if dot_active { 0.7 } else { 0.5 },
                            ..solid
                        };
                        let mut dot = div()
                            .id(format!("seg-fmt-hl-{key}"))
                            .w(px(20.))
                            .h(px(20.))
                            .rounded_full()
                            .flex_shrink_0()
                            .bg(soft_bg)
                            .cursor_pointer();
                        dot = if dot_active {
                            dot.border_2().border_color(wht(0.90))
                        } else {
                            dot.border_1().border_color(gpui::Hsla { a: 0.55, ..solid })
                        };
                        dot = dot.on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            {
                                let entry = this.seg_formats.entry(seg_id).or_default();
                                entry.toggle_highlight(seg_text_len, target_range, key);
                            }
                            this.persist_seg_format(seg_id);
                            this.sel_range = None;
                            this.selected_segment = None;
                            cx.notify();
                        }));
                        pill = pill.child(dot);
                    }
                    pill = pill
                        .child(div().w(px(1.)).h(px(16.)).bg(wht(0.10)))
                        .child(
                            // ml -4: space left of the close icon
                            // then equals its right pill padding.
                            div()
                                .id("seg-fmt-clear")
                                .ml(px(-4.))
                                .w(px(30.))
                                .h(px(30.))
                                .rounded_full()
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .bg(wht(0.0))
                                .hover(|this| this.bg(wht(0.07)))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.selected_segment = None;
                                    this.sel_range = None;
                                    cx.notify();
                                }))
                                .child(huge_icon("cancel", 14., wht(0.75))),
                        );
                    row = row.child(deferred(
                        div()
                            .absolute()
                            .top(px(-20.))
                            .left(px(
                                range_sel
                                    .and_then(|r| r.capsule_left)
                                    .unwrap_or(44.),
                            ))
                            .child(pill),
                    ));
                }
                transcript_body = transcript_body.child(row);
            }
        }

        // No panel header: the meeting meta line above already says
        // the date, duration and line count. The transcript starts
        // directly under the header divider.
        v_flex()
            .flex_1()
            .min_h_0()
            .w_full()
            .py_3()
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .child(
                        div()
                            .id("transcript-scroll")
                            .absolute()
                            .top_0()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.scroll)
                            .on_mouse_move(cx.listener(
                                |this, event: &MouseMoveEvent, _, cx| {
                                    if this.seg_drag_extend(event.position) {
                                        cx.notify();
                                    }
                                },
                            ))
                            .on_mouse_up(
                                gpui::MouseButton::Left,
                                cx.listener(|this, _: &MouseUpEvent, _, cx| {
                                    if this.drag_sel.is_some() {
                                        this.seg_drag_finish();
                                        cx.notify();
                                    }
                                }),
                            )
                            .on_mouse_down(
                                gpui::MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    // Any fresh press voids a stale
                                    // drag-suppress flag (e.g. left set
                                    // by a capsule-button click, which
                                    // stops propagation before either
                                    // click handler could consume it);
                                    // otherwise the next outside click
                                    // would be swallowed.
                                    this.seg_click_suppress = false;
                                }),
                            )
                            .on_click(cx.listener(|this, _, _, cx| {
                                if this.seg_click_suppress {
                                    // Click that ended a drag: the
                                    // finalised range selection stays.
                                    this.seg_click_suppress = false;
                                    return;
                                }
                                if this.selected_segment.is_some()
                                    || this.sel_range.is_some()
                                {
                                    this.clear_seg_selection();
                                    cx.notify();
                                }
                            }))
                            .child(transcript_body),
                    )
                    .child(scroll_bar(&self.scroll)),
            )
            .into_any_element()
    }

    fn transcript_view(
        &self,
        window: &Window,
        id: i64,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let theme = cx.theme().clone();
        // Fall back to a direct store load when the Home filter
        // currently excludes this meeting (rename, tag untoggle).
        let fallback;
        let found = match self.meetings.iter().find(|m| m.id == id) {
            Some(m) => Some(m),
            None => {
                fallback = Self::load_meeting(id);
                fallback.as_ref()
            }
        };
        let Some(meeting) = found else {
            return v_flex()
                .flex_1()
                .min_h_0()
                .h_full()
                .w_full()
                .bg(theme.background)
                .px_6()
                .pt_4()
                .pb_6()
                .gap_4()
                .child(
                    h_flex()
                        .gap_3()
                        .items_center()
                        .child(self.back_button(cx))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child("This meeting is no longer in the library."),
                        ),
                )
                .into_any_element();
        };
        let is_editing = self.editing == Some(id);
        let dur_secs = if self.recording && Some(id) == self.current_meeting {
            self.display_elapsed().as_secs()
        } else {
            meeting.duration_secs.max(0) as u64
        };
        let lines = if self.recording && Some(id) == self.current_meeting && self.showing_live {
            self.segments.len() as i64
        } else {
            meeting.segment_count
        };
        let meta = format!(
            "{} · {} · {} lines",
            Self::meeting_when(&meeting.started_at),
            fmt_elapsed(Duration::from_secs(dur_secs)),
            lines
        );
        let base_time = chrono::NaiveDateTime::parse_from_str(
            &meeting.started_at,
            "%Y-%m-%dT%H:%M:%S",
        )
        .ok();
        let tags_button = self.tags_button(meeting, window, cx);

        // The rename field spans roughly the current title text
        // and grows or shrinks as the text changes, instead of
        // stretching across the whole header.
        // Width from the actually shaped text at the edit font
        // size, so the box hugs the title as it grows while typing
        // with no trailing slack (plus wrapper padding and caret).
        let edit_width = if is_editing {
            let value = self.rename_input.read(cx).value().to_string();
            let run = TextRun {
                len: value.len(),
                font: Font {
                    family: theme.font_family.clone(),
                    features: Default::default(),
                    fallbacks: None,
                    weight: FontWeight::SEMIBOLD,
                    style: FontStyle::Normal,
                },
                color: theme.foreground,
                background_color: None,
                underline: None,
                strikethrough: None,
            };
            let shaped = window
                .text_system()
                .shape_line(value.into(), px(20.), &[run], None);
            (f32::from(shaped.width) + 30.0).clamp(140.0, 700.0)
        } else {
            140.0
        };
        let title_el = if is_editing {
            h_flex()
                .gap_2()
                .items_center()
                .w_full()
                .child(
                    div()
                        .w(px(edit_width))
                        .h(px(39.))
                        .flex().items_center()
                        .flex_shrink_1()
                        .rounded(px(16.))
                        .border(px(1.5))
                        .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.14))
                        .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                        .px_2()
                        .ml(px(-9.5))
                        .track_focus(&self.rename_input.read(cx).focus_handle(cx))
                        .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                            if event.keystroke.key == "escape" {
                                this.cancel_rename(cx);
                                cx.stop_propagation();
                            }
                        }))
                        .child(Input::new(&self.rename_input).w_full().text_xl().font_semibold().appearance(false).bordered(false).focus_bordered(false).px(px(0.)).py(px(0.))),
                )
                .child(self.rename_confirm_cancel(id, cx))
                .into_any_element()
        } else {
            h_flex()
                .gap_2()
                .items_center()
                .child(
                    div()
                        .flex_shrink_1()
                        .text_2xl()
                        .font_semibold()
                        .child(meeting.title.clone()),
                )
                .child(
                    div()
                        .id(format!("rename-btn-{}", id))
                        .size(px(36.))
                        .flex_shrink_0()
                        .rounded_full()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.start_rename(id, window, cx);
                        }))
                        .child(huge_icon(
                            "pencil",
                            18.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                        )),
                )
                .into_any_element()
        };

        // Recording controls belong to the live meeting only; viewing
        // a finished meeting shows just its own actions.
        let is_live_view = self.recording && Some(id) == self.current_meeting;
        // Export waits until recording stops; Tags stays available
        // (it only attaches labels and works mid-meeting). Paused
        // is a subset of recording, so one condition covers both.
        let export_disabled = is_live_view;
        let export_hover_bg = gpui_kit::hsla(0.0, 0.0, 1.0, if export_disabled { 0.02 } else { 0.08 });
        let export_button = h_flex()
            .id(format!("export-md-{}", id))
            .gap_2()
            .items_center()
            .h(px(36.))
            .px_3()
            .rounded_full()
            .border_1()
            .border_color(gpui_kit::hsla(
                0.0,
                0.0,
                1.0,
                if export_disabled { 0.06 } else { 0.10 },
            ))
            .bg(gpui_kit::hsla(
                0.0,
                0.0,
                1.0,
                if export_disabled { 0.02 } else { 0.04 },
            ))
            .cursor(if export_disabled {
                gpui::CursorStyle::OperationNotAllowed
            } else {
                gpui::CursorStyle::PointingHand
            })
            .text_sm()
            .font_medium()
            .text_color(gpui_kit::hsla(
                0.0,
                0.0,
                1.0,
                if export_disabled { 0.38 } else { 0.88 },
            ))
            .hover(move |this| this.bg(export_hover_bg))
            .on_click(cx.listener(move |this, _, _, cx| {
                if !export_disabled {
                    this.export_meeting(id, cx);
                }
                cx.stop_propagation();
            }))
            .child(huge_icon(
                "download",
                16.,
                gpui_kit::hsla(
                    0.394,
                    0.77,
                    0.62,
                    if export_disabled { 0.35 } else { 1.0 },
                ),
            ))
            .child("Export MD")
            .into_any_element();

        v_flex()
            .flex_1()
            .min_h_0()
            .h_full()
            .w_full()
            .bg(theme.background)
            .px(px(64.))
            .pt_6()
            .pb_6()
            .gap_4()
            .child(
                v_flex()
                    .gap_3()
                    .w_full()
                    .pb_4()
                    .border_b_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06))
                    // Back owns its row; the title row below starts
                    // at the transcript text line (segment rows carry
                    // 12px of horizontal padding), so title, meta and
                    // spoken text all share one left edge.
                    .child(
                        h_flex()
                            .w_full()
                            .child(self.back_button(cx)),
                    )
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .w_full()
                            .child(
                                div()
                                    .flex_1()
                                    .pl(px(12.))
                                    .child(title_el),
                            )
                            .child(if is_live_view {
                                self.recording_controls(cx, &theme)
                            } else {
                                div().into_any_element()
                            })
                            .child(export_button)
                            .child(tags_button),
                    )
                    .child(
                        div()
                            .pl(px(12.))
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(meta),
                    )
                    .child(
                        div()
                            .pl(px(12.))
                            .child(self.participants_row(id, window, cx)),
                    )
                    .child(
                        div()
                            .pl(px(12.))
                            .child(Self::meeting_tags_row(meeting, &theme)),
                    )
            )
            .child(self.banners(&theme))
            .child(self.transcript_panel(Some(id), cx, &theme, base_time))
            .into_any_element()
    }

    /// Settings page: one scrollable column (Audio, Tags, Shortcut),
    /// zinc cards matching the rest of the app.
    /// Settings sections column shared by the page and the pop-over.
    /// Profile section: avatar picture and display name, stored
    /// locally in the app_settings table.
    fn settings_profile_section(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let name_focused = self
            .profile_name_input
            .read(cx)
            .focus_handle(cx)
            .is_focused(window);
        let name_dirty =
            self.profile_name_input.read(cx).value().trim() != self.profile_name;
        let dirty = name_dirty
            || self.profile_image_draft.is_some()
            || self.profile_preset_draft.is_some();
        let (eff_image, eff_preset) = self.effective_avatar();
        let draft_name = self
            .profile_name_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        let draft_initials = Self::initials_of(if draft_name.is_empty() {
            &self.profile_name
        } else {
            &draft_name
        });
        let accent = gpui_kit::hsla(0.357, 0.72, 0.42, 1.0);
        let remove_visible = eff_image.is_some() || eff_preset.is_some();

        let mut preset_row = h_flex().gap_2().items_center().flex_wrap().w_full();
        preset_row = preset_row.child(self.preset_swatch(None, cx));
        for (key, _path) in BUNDLED_AVATARS {
            preset_row = preset_row.child(self.preset_swatch(Some(key), cx));
        }

        v_flex()
            .gap_6()
            .w_full()
            .child(
                h_flex()
                    .gap_5()
                    .items_center()
                    .w_full()
                    .child(Self::avatar_circle(
                        84.,
                        eff_image.as_ref(),
                        eff_preset.as_deref(),
                        &draft_initials,
                    ))
                    .child(
                        v_flex()
                            .gap_2()
                            .child(
                                div()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                    .child("Profile picture"),
                            )
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        h_flex()
                                            .id("profile-pick-btn")
                                            .gap_2()
                                            .items_center()
                                            .h(px(36.))
                                            .px_3()
                                            .rounded_full()
                                            .border_1()
                                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                                            .cursor_pointer()
                                            .text_sm()
                                            .font_medium()
                                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.pick_profile_image(cx);
                                                cx.stop_propagation();
                                            }))
                                            .child(huge_icon(
                                                "image",
                                                16.,
                                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                                            ))
                                            .child("Choose image"),
                                    )
                                    .child(if remove_visible {
                                        div()
                                            .id("profile-remove-btn")
                                            .h(px(36.))
                                            .px_3()
                                            .rounded_full()
                                            .flex()
                                            .items_center()
                                            .cursor_pointer()
                                            .text_sm()
                                            .font_medium()
                                            .text_color(gpui_kit::hsla(0.972, 0.89, 0.68, 1.0))
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.0, 0.85, 0.60, 0.14))
                                            })
                                            .gap_2()
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.stage_remove_avatar(cx);
                                                cx.stop_propagation();
                                            }))
                                            .child(huge_icon(
                                                "trash",
                                                14.,
                                                gpui_kit::hsla(0.972, 0.89, 0.68, 1.0),
                                            ))
                                            .child("Remove")
                                            .into_any_element()
                                    } else {
                                        div().into_any_element()
                                    }),
                            )
                    ),
            )
            .child(
                v_flex()
                    .gap_2()
                    .w_full()
                    .child(
                        div()
                            .text_sm()
                            .font_medium()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                            .child("Or pick one of these"),
                    )
                    .child(preset_row)
            )
            .child(
                v_flex()
                    .gap_2()
                    .w_full()
                    .child(
                        div()
                            .text_sm()
                            .font_medium()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                            .child("Display name"),
                    )
                    .child(
                        div()
                            .w(px(340.))
                            .h(px(40.))
                            .rounded(px(12.))
                            .border_1()
                            .border_color(if name_focused {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.38)
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
                            })
                            .bg(if name_focused {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
                            })
                            .flex()
                            .items_center()
                            .px_2()
                            .capture_any_mouse_down(cx.listener(|this, _, _, _| {
                                this.modal_input_press = true;
                            }))
                            .child(
                                Input::new(&self.profile_name_input)
                                    .w_full()
                                    .appearance(false)
                                    .bordered(false)
                                    .focus_bordered(false),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child("Shown only in this app, so your meetings feel like yours."),
                    ),
            )
            .child(
                h_flex()
                    .w_full()
                    .child(
                        h_flex()
                            .id("profile-save-btn")
                            .gap_2()
                            .items_center()
                            .h(px(38.))
                            .px_4()
                            .rounded_full()
                            .bg(if dirty {
                                accent
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
                            })
                            .cursor(if dirty {
                                gpui::CursorStyle::PointingHand
                            } else {
                                gpui::CursorStyle::OperationNotAllowed
                            })
                            .text_sm()
                            .font_semibold()
                            .text_color(if dirty {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.55)
                            })
                            .hover(move |this| {
                                this.bg(if dirty {
                                    gpui_kit::hsla(0.357, 0.72, 0.48, 1.0)
                                } else {
                                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.09)
                                })
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if dirty {
                                    this.commit_profile_name(cx);
                                }
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "check",
                                16.,
                                if dirty {
                                    gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)
                                } else {
                                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.55)
                                },
                            ))
                            .child("Save profile"),
                    ),
            )
            .into_any_element()
    }

    /// Audio section: live levels plus microphone and system-audio
    /// source pickers (shared with the meeting flow).
    /// (mic, system, live) levels from whichever capture is running:
    /// the meeting or the Audio page's meter preview.
    fn audio_levels(&self) -> (f32, f32, bool) {
        if let Some(cap) = &self.capture {
            let active = self.recording && !self.paused;
            (cap.level(true), cap.level(false), active)
        } else if let Some(cap) = &self.meter_capture {
            (cap.level(true), cap.level(false), true)
        } else {
            (0.0, 0.0, false)
        }
    }

    /// Wide segmented level bar on its own line under the source.
    fn level_bar(level: f32, active: bool) -> gpui_kit::AnyElement {
        let lit = if active {
            (level.max(0.0).sqrt().clamp(0.0, 1.0) * 28.0) as usize
        } else {
            0
        };
        let mut bar = h_flex().gap_1().items_center().w_full();
        for i in 0..28 {
            bar = bar.child(
                div()
                    .flex_1()
                    .h(px(10.))
                    .rounded_full()
                    .bg(if i < lit {
                        gpui_kit::hsla(0.0, 0.0, 0.92, 1.0)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
                    }),
            );
        }
        bar.into_any_element()
    }

    fn settings_audio_section(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let (mic_level, sys_level, live) = self.audio_levels();
        v_flex()
            .gap_6()
            .w_full()
            .child(self.audio_source_block(
                cx,
                &theme,
                "mic",
                "mic",
                "Input",
                "Your voice",
                mic_level,
                live,
            ))
            .child(self.audio_source_block(
                cx,
                &theme,
                "sys",
                "volume",
                "Output",
                "Everyone else in the meeting",
                sys_level,
                live,
            ))
            .child(
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(if self.recording {
                        "Levels are live from the running meeting capture. Inputs are locked while recording."
                    } else {
                        "Levels preview live while this page is open, so you can check a source before recording."
                    }),
            )
            .into_any_element()
    }

    /// One audio source block: header, its own level line, and a
    /// dropdown listing the available inputs for that source.
    fn audio_source_block(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        kind: &'static str,
        icon: &'static str,
        title: &str,
        subtitle: &str,
        level: f32,
        live: bool,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let is_mic = kind == "mic";
        let recording = self.recording;
        let open = self.audio_dropdown == Some(kind) && !recording;
        let refreshing = self.audio_refreshing == Some(kind);
        let current = if is_mic {
            self.mic_hint()
        } else {
            self.sys_hint()
        };

        // Dropdown rows: Default first, then every enumerated device.
        let mut panel = v_flex()
            .gap_1()
            .w_full()
            .p_1()
            .rounded(px(12.))
            .border_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
            .bg(gpui_kit::hsla(0.0, 0.0, 0.11, 1.0))
            .shadow_lg()
            .occlude();
        if open {
            let mut options: Vec<(Option<String>, String, bool)> = vec![(
                None,
                "System default".to_string(),
                if is_mic {
                    self.selected_mic.is_none()
                } else {
                    self.selected_sys.is_none()
                },
            )];
            if is_mic {
                for m in &self.mic_sources {
                    options.push((
                        Some(m.serial.clone()),
                        m.description.clone(),
                        self.selected_mic.as_deref() == Some(m.serial.as_str()),
                    ));
                }
            } else {
                for m in &self.sys_sources {
                    options.push((
                        Some(m.serial.clone()),
                        m.description.clone(),
                        self.selected_sys.as_deref() == Some(m.serial.as_str()),
                    ));
                }
            }
            for (idx, (serial, label, selected)) in options.into_iter().enumerate() {
                let row_id = format!(
                    "audio-{}-opt-{}",
                    kind,
                    serial.as_deref().unwrap_or("default")
                );
                let serial_for_click = serial.clone();
                panel = panel.child(
                    h_flex()
                        .id(row_id)
                        .gap_2()
                        .items_center()
                        .w_full()
                        .h(px(36.))
                        .px_2()
                        .rounded(px(8.))
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if this.recording {
                                return;
                            }
                            if is_mic {
                                this.selected_mic = serial_for_click.clone();
                                save_selected_mic(&this.selected_mic);
                            } else {
                                this.selected_sys = serial_for_click.clone();
                                save_selected_sys(&this.selected_sys);
                            }
                            this.audio_dropdown = None;
                            cx.notify();
                            cx.stop_propagation();
                        }))
                        .child(
                            div()
                                .w(px(18.))
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(
                                    div()
                                        .size(px(16.))
                                        .rounded_full()
                                        .border_1()
                                        .border_color(if selected {
                                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.85)
                                        } else {
                                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.28)
                                        })
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .child(if selected {
                                            div()
                                                .size(px(6.))
                                                .rounded_full()
                                                .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                                                .into_any_element()
                                        } else {
                                            div().into_any_element()
                                        }),
                                ),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_sm()
                                .font_medium()
                                .text_color(if selected {
                                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.96)
                                } else {
                                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.82)
                                })
                                .child(label),
                        )
                        .with_animation(
                            format!(
                                "audio-opt-{}-{}-{}",
                                kind,
                                idx,
                                self.audio_refresh_gen
                            ),
                            Animation::new(Duration::from_millis(
                                120 + (idx as u64) * 60,
                            ))
                            .with_easing(gpui::ease_out_quint()),
                            |this, delta| this.opacity(delta),
                        ),
                );
            }
            let refresh_icon: gpui_kit::AnyElement = {
                let base = div().child(huge_icon(
                    "refresh",
                    15.,
                    gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                ));
                if refreshing {
                    base.with_animation(
                        format!("audio-refresh-icon-{}", kind),
                        Animation::new(Duration::from_millis(900))
                            .repeat()
                            .with_easing(gpui::pulsating_between(0.35, 1.0)),
                        |this, delta| this.opacity(delta),
                    )
                    .into_any_element()
                } else {
                    base.into_any_element()
                }
            };
            panel = panel
                .child(div().mx_2().h(px(1.)).bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)))
                .child(
                    h_flex()
                        .id(format!("audio-{}-refresh", kind))
                        .gap_2()
                        .items_center()
                        .w_full()
                        .h(px(36.))
                        .px_2()
                        .rounded(px(8.))
                        .cursor_pointer()
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if this.recording || this.audio_refreshing.is_some() {
                                return;
                            }
                            this.audio_refreshing = Some(kind);
                            let slot = this.audio_refresh_result.clone();
                            std::thread::spawn(move || {
                                let result = if is_mic {
                                    AudioRefreshResult::Mic(
                                        audio::list_mic_sources(),
                                        audio::default_source_target(),
                                    )
                                } else {
                                    AudioRefreshResult::Sys(
                                        audio::list_system_sources(),
                                        audio::default_system_target(),
                                    )
                                };
                                if let Ok(mut s) = slot.lock() {
                                    *s = Some(result);
                                }
                            });
                            cx.notify();
                            cx.stop_propagation();
                        }))
                        .child(
                            div()
                                .w(px(18.))
                                .flex_shrink_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(refresh_icon),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .text_sm()
                                .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.82))
                                .child(if refreshing {
                                    "Refreshing…"
                                } else {
                                    "Refresh devices"
                                }),
                        ),
                );
        }

        v_flex()
            .gap_3()
            .w_full()
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .w_full()
                    .child(huge_icon(
                        icon,
                        20.,
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.88),
                    ))
                    .child(
                        v_flex()
                            .gap_1()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                                    .child(title.to_string()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(subtitle.to_string()),
                            ),
                    ),
            )
            .child(
                v_flex()
                    .gap_2()
                    .w_full()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .w_full()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(if is_mic {
                                        "Input level"
                                    } else {
                                        "Output level"
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(if live {
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.62)
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(if live { "Live" } else { "Idle" }),
                            ),
                    )
                    .child(Self::level_bar(level, live)),
            )
            .child(
                div()
                    .relative()
                    .w_full()
                    .child(
                h_flex()
                    .id(format!("audio-dd-{}", kind))
                    .gap_2()
                    .items_center()
                    .w_full()
                    .h(px(40.))
                    .px_3()
                    .rounded(px(12.))
                    .border_1()
                    .border_color(if open {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.38)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
                    })
                    .bg(if open {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
                    })
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        if this.recording {
                            return;
                        }
                        this.audio_dropdown = if this.audio_dropdown == Some(kind) {
                            None
                        } else {
                            Some(kind)
                        };
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(huge_icon(icon, 16., gpui_kit::hsla(0.0, 0.0, 1.0, 0.62)))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_sm()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                            .child(current),
                    )
                    .child(huge_icon(
                        if open {
                            "chevron-up"
                        } else {
                            "chevron-down"
                        },
                        16.,
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                    )),
                    )
                    .child(if open {
                        deferred(
                            div()
                                .absolute()
                                .top(px(48.))
                                .left_0()
                                .right_0()
                                .child(panel),
                        )
                        .into_any_element()
                    } else {
                        div().into_any_element()
                    }),
            )
            .child(if recording {
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child("Stop recording to change this input.")
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .into_any_element()
    }

    /// Tags section: pill composer for new tags and the tag list
    /// with meeting counts and delete buttons.
    fn settings_tags_section(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        if self.tags_list.is_empty() {
            // Vertically centred in the panel: panel height mirrors
            // settings_modal (82% of window height, clamped).
            let vh = f32::from(window.viewport_size().height);
            let panel_h = (vh * 0.82).clamp(420.0, 760.0);
            let top_pad = (((panel_h - 284.0) / 2.0) - 56.0).max(16.0);
            return v_flex()
                .gap_2()
                .items_center()
                .w_full()
                .pt(px(top_pad))
                .pb(px(8.))
                .child(
                    div()
                        .size(px(72.))
                        .rounded_full()
                        .border_1()
                        .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                        .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(huge_icon(
                            "tag",
                            34.,
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.55),
                        )),
                )
                .child(
                    div()
                        .text_base()
                        .font_semibold()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                        .child("No tags yet"),
                )
                .child(
                    div()
                        .w(px(380.))
                        .text_sm()
                        .text_center()
                        .text_color(theme.muted_foreground)
                        .child(
                            "Tags organise your meetings by project, topic or \
                             anything else. Create your first tag to get started.",
                        ),
                )
                .child(
                    div()
                        .id("settings-tag-new-empty")
                        .mt_2()
                        .h(px(40.))
                        .px_5()
                        .gap_2()
                        .rounded_full()
                        .bg(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .text_sm()
                        .font_semibold()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 0.10, 1.0))
                        .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.open_tag_modal(window, cx);
                            cx.stop_propagation();
                        }))
                        .child(huge_icon(
                            "plus",
                            16.,
                            gpui_kit::hsla(0.0, 0.0, 0.10, 1.0),
                        ))
                        .child("Create a tag"),
                )
                .into_any_element();
        }

        // Existing tags: wrapping side-by-side chips with edit and delete actions.
        let mut rows = h_flex().flex_wrap().gap_2().w_full();
        for info in &self.tags_list {
            let tid = info.id;
            let pill_ink = tag_ink(&info.color);
            rows = rows.child(
                h_flex()
                    .gap_1()
                    .items_center()
                    .p_1()
                    .rounded_full()
                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.03))
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)))
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .px_2()
                            .py_1()
                            .rounded_full()
                            .bg(tag_tint(&info.color, 0.14))
                            .child(huge_icon(tag_icon_key(&info.icon), 13., pill_ink))
                            .child(
                                div()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(pill_ink)
                                    .child(info.name.clone()),
                            ),
                    )
                    .child(
                        div()
                            .id(format!("settings-tag-edit-{}", tid))
                            .size(px(26.))
                            .flex_shrink_0()
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.open_tag_edit_modal(tid, window, cx);
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "pencil",
                                13.,
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.56),
                            )),
                    )
                    .child(
                        div()
                            .id(format!("settings-tag-delete-{}", tid))
                            .size(px(26.))
                            .flex_shrink_0()
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .hover(|this| {
                                this.bg(gpui_kit::hsla(0.972, 0.89, 0.60, 0.14))
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.ask_delete_tag(tid, cx);
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "trash",
                                13.,
                                gpui_kit::hsla(0.972, 0.65, 0.68, 0.78),
                            )),
                    ),
            );
        }

        v_flex()
            .gap_4()
            .w_full()
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .w_full()
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child(format!(
                                "{} tag{}",
                                self.tags_list.len(),
                                if self.tags_list.len() == 1 { "" } else { "s" }
                            )),
                    )
                    .child(
                        div()
                            .id("settings-tag-new")
                            .h(px(38.))
                            .px_4()
                            .gap_2()
                            .flex_shrink_0()
                            .rounded_full()
                            .bg(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .text_sm()
                            .font_semibold()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 0.10, 1.0))
                            .hover(|this| {
                                this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
                            })
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.open_tag_modal(window, cx);
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "plus",
                                15.,
                                gpui_kit::hsla(0.0, 0.0, 0.10, 1.0),
                            ))
                            .child("New tag"),
                    ),
            )
            .child(rows)
            .child(
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child("Deleting a tag also removes it from every meeting."),
            )
            .into_any_element()
    }

    /// New-tag modal over the Settings panel: name, colour and icon
    /// pickers with a live chip preview (the same chip the home
    /// table shows). Rendered only while `tag_modal_open`.
    fn tag_create_modal(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let tag_focused = self
            .settings_tag_input
            .read(cx)
            .focus_handle(cx)
            .is_focused(window);
        let ink = tag_ink(&self.new_tag_color);
        let preview_raw = self.settings_tag_input.read(cx).value().trim().to_string();
        let preview_empty = preview_raw.is_empty();
        let preview_name = if preview_empty {
            "Tag name".to_string()
        } else {
            preview_raw
        };
        let can_create = !preview_empty;
        let editing = self.tag_editing.is_some();

        // Colour swatches for the new tag.
        let mut swatches = h_flex().gap_2().items_center().flex_wrap().w_full();
        for (key, _label) in TAG_COLORS {
            let selected = self.new_tag_color == key;
            let key_owned = key.to_string();
            let swatch = div()
                .id(format!("tag-color-{key}"))
                .size(px(28.))
                .flex_shrink_0()
                .rounded_full()
                .bg(tag_swatch(key))
                .flex()
                .items_center()
                .justify_center()
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.new_tag_color = key_owned.clone();
                    cx.notify();
                    cx.stop_propagation();
                }))
                .child(if selected {
                    huge_icon("check", 13., gpui_kit::hsla(0.0, 0.0, 1.0, 0.95))
                        .into_any_element()
                } else {
                    div().into_any_element()
                });
            swatches = swatches.child(if selected {
                swatch
                    .border_2()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.90))
                    .into_any_element()
            } else {
                swatch
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                    .into_any_element()
            });
        }

        // Icon choices for the new tag.
        let mut icon_grid = h_flex().gap_2().flex_wrap().w_full();
        for (key, _label) in TAG_ICONS {
            let selected = self.new_tag_icon == key;
            let key_owned = key.to_string();
            icon_grid = icon_grid.child(
                div()
                    .id(format!("tag-icon-{key}"))
                    .size(px(38.))
                    .flex_shrink_0()
                    .rounded(px(11.))
                    .border_1()
                    .border_color(if selected {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.45)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)
                    })
                    .bg(if selected {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
                    })
                    .flex()
                    .items_center()
                    .justify_center()
                    .cursor_pointer()
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.new_tag_icon = key_owned.clone();
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(huge_icon(
                        key,
                        18.,
                        if selected {
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.95)
                        } else {
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.62)
                        },
                    )),
            );
        }

        div()
            .absolute()
            .inset_0()
            .bg(gpui_kit::hsla(0.0, 0.0, 0.0, 0.55))
            .flex()
            .items_center()
            .justify_center()
            .occlude()
            .child(
                v_flex()
                    .gap_5()
                    .w(px(520.))
                    .p_6()
                    .rounded(px(20.))
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.09))
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.13, 1.0))
                    .shadow_lg()
                    .occlude()
                    .child(
                        h_flex()
                            .gap_3()
                            .items_start()
                            .w_full()
                            .child(
                                v_flex()
                                    .gap_1()
                                    .flex_1()
                                    .min_w_0()
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .items_center()
                                            .child(
                                                div()
                                                    .h(px(24.))
                                                    .flex()
                                                    .items_center()
                                                    .child(huge_icon(
                                                        "tag",
                                                        18.,
                                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.90),
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .text_base()
                                                    .font_semibold()
                                                    .text_color(gpui_kit::hsla(
                                                        0.0, 0.0, 1.0, 0.95,
                                                    ))
                                                    .child(if editing {
                                                        "Edit tag"
                                                    } else {
                                                        "New tag"
                                                    }),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(
                                                "It shows up as a chip wherever the tag is used.",
                                            ),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .gap_1()
                                    .items_center()
                                    .mt_1()
                                    .px_2()
                                    .py_1()
                                    .rounded_full()
                                    .bg(tag_tint(&self.new_tag_color, 0.14))
                                    .child(huge_icon(&self.new_tag_icon, 13., ink))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_medium()
                                            .text_color(if preview_empty {
                                                theme.muted_foreground
                                            } else {
                                                ink
                                            })
                                            .child(preview_name),
                                    ),
                            )
                            .child(
                                div()
                                    .id("tag-modal-close")
                                    .size(px(36.))
                                    .flex_shrink_0()
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .hover(|this| {
                                        this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.close_tag_modal(window, cx);
                                        cx.stop_propagation();
                                    }))
                                    .child(huge_icon(
                                        "cancel",
                                        20.,
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .h(px(40.))
                            .w_full()
                            .rounded(px(18.))
                            .border_1()
                            .border_color(if tag_focused {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.38)
                            } else {
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
                            })
                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                            .flex()
                            .items_center()
                            .gap_2()
                            .px_4()
                            .capture_any_mouse_down(cx.listener(|this, _, _, _| {
                                this.modal_input_press = true;
                            }))
                            .on_key_down(cx.listener(
                                move |this, event: &KeyDownEvent, window, cx| {
                                    if event.keystroke.key == "enter" {
                                        this.commit_settings_tag(window, cx);
                                        cx.stop_propagation();
                                    }
                                },
                            ))
                            .child(huge_icon(&self.new_tag_icon, 16., ink))
                            .child(
                                Input::new(&self.settings_tag_input)
                                    .flex_1()
                                    .appearance(false)
                                    .bordered(false)
                                    .focus_bordered(false),
                            ),
                    )
                    .child(
                        v_flex()
                            .gap_2()
                            .w_full()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child("Colour"),
                            )
                            .child(swatches),
                    )
                    .child(
                        v_flex()
                            .gap_2()
                            .w_full()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child("Icon"),
                            )
                            .child(icon_grid),
                    )
                    .child(
                        h_flex()
                            .justify_end()
                            .gap_2()
                            .w_full()
                            .child(
                                div()
                                    .id("tag-modal-cancel")
                                    .h(px(38.))
                                    .px_4()
                                    .rounded_full()
                                    .border_1()
                                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                                    .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .text_sm()
                                    .font_medium()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                                    .hover(|this| {
                                        this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.close_tag_modal(window, cx);
                                        cx.stop_propagation();
                                    }))
                                    .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("tag-modal-create")
                                    .h(px(38.))
                                    .px_5()
                                    .gap_2()
                                    .flex_shrink_0()
                                    .rounded_full()
                                    .bg(if can_create {
                                        gpui_kit::hsla(0.0, 0.0, 0.92, 1.0)
                                    } else {
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor(if can_create {
                                        gpui::CursorStyle::PointingHand
                                    } else {
                                        gpui::CursorStyle::OperationNotAllowed
                                    })
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(if can_create {
                                        gpui_kit::hsla(0.0, 0.0, 0.10, 1.0)
                                    } else {
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.50)
                                    })
                                    .hover(move |this| {
                                        this.bg(if can_create {
                                            gpui_kit::hsla(0.0, 0.0, 1.0, 1.0)
                                        } else {
                                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.06)
                                        })
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        if can_create {
                                            this.commit_settings_tag(window, cx);
                                        }
                                        cx.stop_propagation();
                                    }))
                                    .child(huge_icon(
                                        if editing { "check" } else { "plus" },
                                        15.,
                                        if can_create {
                                            gpui_kit::hsla(0.0, 0.0, 0.10, 1.0)
                                        } else {
                                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.50)
                                        },
                                    ))
                                    .child(if editing {
                                        "Save changes"
                                    } else {
                                        "Create tag"
                                    }),
                            ),
                    ),
            )
            .into_any_element()
    }



    /// Shortcut section: current combo as a keycap, click-to-capture
    /// box, change and reset actions.
    fn settings_shortcut_section(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        v_flex()
            .gap_6()
            .w_full()
            .child(self.shortcut_block(
                cx,
                &theme,
                "Meeting recording",
                "Toggle a meeting recording from anywhere.",
                &self.shortcut.clone(),
                ShortcutTarget::Meeting,
                "shortcut-capture",
                "shortcut-change",
                "shortcut-reset",
            ))
            .child(
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child(
                        "This shortcut is saved on this device and applied to \
                         GNOME's custom keybindings right away; the background \
                         watcher keeps it in sync. No shell \
                         restart needed.",
                    ),
            )
            .child(
                v_flex()
                    .gap_3()
                    .w_full()
                    .child(
                        v_flex()
                            .gap_1()
                            .child(
                                div()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                                    .child("Auto-detect meetings"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(
                                        "Ask before transcribing when a meeting app seems live. \
                                         When off, the background watcher exits and never prompts.",
                                    ),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap_3()
                            .items_center()
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme.muted_foreground)
                                    .child("Detection"),
                            )
                            .child(self.small_btn(
                                "auto-detect-toggle".to_string(),
                                if self.auto_detect_meetings {
                                    "On".to_string()
                                } else {
                                    "Off".to_string()
                                },
                                self.auto_detect_meetings,
                                cx,
                                |this, cx| {
                                    let next = !this.auto_detect_meetings;
                                    this.apply_auto_detect_change(next);
                                    cx.notify();
                                },
                            )),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(if self.auto_detect_meetings {
                                "The watcher runs in the background and watches for meeting apps."
                            } else {
                                "The watcher is off. Your shortcut still applies when you change it here."
                            }),
                    ),
            )
            .into_any_element()
    }

    /// One shortcut block: title, current keycap, click-to-capture
    /// box, and change/reset actions for the given target.
    fn shortcut_block(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        title: &str,
        hint: &str,
        value: &str,
        target: ShortcutTarget,
        capture_id: &'static str,
        change_id: &'static str,
        reset_id: &'static str,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let capturing = self.shortcut_capturing == Some(target);
        let focus = match target {
            ShortcutTarget::Meeting => self.shortcut_focus.clone(),
        };
        let focus_for_click = focus.clone();
        let focus_for_button = focus.clone();
        v_flex()
            .gap_3()
            .w_full()
            .child(
                v_flex()
                    .gap_1()
                    .child(
                        div()
                            .text_sm()
                            .font_semibold()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                            .child(title.to_string()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(hint.to_string()),
                    ),
            )
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .child(
                        div()
                            .text_sm()
                            .text_color(theme.muted_foreground)
                            .child("Current shortcut"),
                    )
                    .child(
                        div()
                            .px_3()
                            .py_1()
                            .rounded(px(10.))
                            .border_1()
                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06))
                            .text_sm()
                            .font_semibold()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 0.92, 1.0))
                            .child(shortcut_label(value)),
                    ),
            )
            .child(
                div()
                    .id(capture_id)
                    .track_focus(&focus)
                    .on_key_down(cx.listener(
                        move |this, event: &KeyDownEvent, _, cx| {
                            if this.shortcut_capturing != Some(target) {
                                return;
                            }
                            if event.keystroke.key == "escape" {
                                this.shortcut_capturing = None;
                                cx.stop_propagation();
                                cx.notify();
                                return;
                            }
                            if let Some(combo) =
                                capture_shortcut_from_keystroke(&event.keystroke)
                            {
                                match target {
                                    ShortcutTarget::Meeting => {
                                        this.apply_shortcut_change(combo)
                                    }
                                }
                                cx.stop_propagation();
                            }
                            cx.notify();
                        },
                    ))
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.shortcut_capturing = Some(target);
                        window.focus(&focus_for_click, cx);
                        cx.notify();
                    }))
                    .w_full()
                    .px_4()
                    .py_3()
                    .rounded(px(12.))
                    .border_1()
                    .border_color(if capturing {
                        gpui_kit::hsla(0.553, 0.93, 0.48, 0.45)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
                    })
                    .bg(if capturing {
                        gpui_kit::hsla(0.553, 0.93, 0.48, 0.10)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.04)
                    })
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .cursor_pointer()
                    .child(if capturing {
                        "Press a shortcut combo now… (Esc to cancel)"
                    } else {
                        "Click here, then press a new shortcut"
                    }),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        h_flex()
                            .id(change_id)
                            .gap_2()
                            .items_center()
                            .h(px(36.))
                            .px_3()
                            .rounded_full()
                            .border_1()
                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                            .cursor_pointer()
                            .text_sm()
                            .font_medium()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.88))
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.shortcut_capturing = Some(target);
                                window.focus(&focus_for_button, cx);
                                cx.notify();
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "keyboard",
                                16.,
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.62),
                            ))
                            .child("Change shortcut"),
                    )
                    .child(self.small_btn(
                        reset_id.to_string(),
                        "Reset".to_string(),
                        false,
                        cx,
                        move |this, cx| {
                            match target {
                                ShortcutTarget::Meeting => this.apply_shortcut_change(
                                    DEFAULT_SHORTCUT.to_string(),
                                ),
                            }
                            cx.notify();
                        },
                    )),
            )
            .into_any_element()
    }

    /// All sections stacked (legacy full-page settings path).
    fn settings_all_sections(
        &self,
        window: &Window,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        v_flex()
            .gap_10()
            .w_full()
            .px_1()
            .py_1()
            .child(self.settings_profile_section(window, cx, theme))
            .child(self.settings_audio_section(cx, theme))
            .child(self.settings_tags_section(window, cx, theme))
            .child(self.settings_shortcut_section(cx, theme))
            .into_any_element()
    }

    fn settings_view(&self, window: &Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let theme = cx.theme().clone();
        let column = self.settings_all_sections(window, cx, &theme);

        v_flex()
            .flex_1()
            .min_h_0()
            .h_full()
            .w_full()
            .bg(theme.background)
            .px(px(64.))
            .pt_4()
            .pb_6()
            .gap_4()
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .w_full()
                    .child(self.back_button(cx))
                    .child(div().text_2xl().font_semibold().child("Settings")),
            )
            .child(self.banners(&theme))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(
                        div()
                            .id("settings-scroll")
                            .absolute()
                            .top_0()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.settings_scroll)
                            .child(column),
                    )
                    .child(scroll_bar(&self.settings_scroll)),
            )
            .into_any_element()
    }

    /// Settings as a centered modal page at about 78% of the
    /// window: a navigation sidebar on the left (profile header,
    /// section items, footer) and the active section in the main
    /// panel on the right.
    fn settings_modal(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
        window: &Window,
    ) -> gpui_kit::AnyElement {
        if !self.settings_open {
            return div().into_any_element();
        }
        let theme = theme.clone();
        let vp = window.viewport_size();
        let panel_w = (f32::from(vp.width) * 0.78).clamp(640.0, 1040.0);
        let panel_h = (f32::from(vp.height) * 0.82).clamp(420.0, 760.0);
        let sections: [(&str, &str); 4] = [
            ("Profile", "user"),
            ("Audio", "mic"),
            ("Tags", "tag"),
            ("Shortcut", "keyboard"),
        ];
        let active_label = sections[self.settings_tab.min(3)].0;

        let mut nav = v_flex().gap_1().w_full();
        for (idx, (label, icon)) in sections.iter().enumerate() {
            let active = self.settings_tab == idx;
            nav = nav.child(
                h_flex()
                    .id(format!("settings-nav-{}", idx))
                    .gap(px(10.))
                    .items_center()
                    .w_full()
                    .h(px(38.))
                    .px_3()
                    .rounded(px(10.))
                    .cursor_pointer()
                    .bg(if active {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.08)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.0)
                    })
                    .text_sm()
                    .font_medium()
                    .text_color(if active {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.95)
                    } else {
                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.68)
                    })
                    .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.05)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.settings_tab = idx;
                        this.audio_dropdown = None;
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(huge_icon(
                        icon,
                        17.,
                        if active {
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.95)
                        } else {
                            gpui_kit::hsla(0.0, 0.0, 1.0, 0.62)
                        },
                    ))
                    .child(label.to_string()),
            );
        }

        let sidebar = v_flex()
            .w(px(224.))
            .flex_shrink_0()
            .h_full()
            .px_4()
            .py_5()
            .gap(px(28.))
            .border_r_1()
            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.02))
            .child(
                h_flex()
                    .id("settings-profile-head")
                    .gap_3()
                    .items_center()
                    .w_full()
                    .px_1()
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.settings_tab = 0;
                        this.audio_dropdown = None;
                        cx.notify();
                        cx.stop_propagation();
                    }))
                    .child(self.profile_avatar(40.))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.92))
                                    .child(if self.profile_name.is_empty() {
                                        "Your profile".to_string()
                                    } else {
                                        self.profile_name.clone()
                                    }),
                            ),
                    ),
            )
            .child(nav)
            .child(div().flex_1())
            .child(
                v_flex()
                    .gap_2()
                    .w_full()
                    .child(match &self.update_state {
                        updater::UpdateState::Available(asset) => h_flex()
                            .id("settings-update-now")
                            .items_center()
                            .justify_between()
                            .w_full()
                            .px_3()
                            .py_2()
                            .rounded(px(10.))
                            .bg(tag_tint("sky", 0.16))
                            .hover(|this| this.bg(tag_tint("sky", 0.24)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.start_update(cx);
                                cx.stop_propagation();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .font_semibold()
                                    .text_color(tag_ink("sky"))
                                    .child(format!("Update to {}", asset.version)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_medium()
                                    .text_color(tag_ink("sky"))
                                    .child("Update now"),
                            )
                            .into_any_element(),
                        updater::UpdateState::Updating(ver) => div()
                            .text_xs()
                            .text_color(tag_ink("sky"))
                            .child(format!("Updating to {ver}…"))
                            .into_any_element(),
                        updater::UpdateState::Checking => div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child("Checking for updates…")
                            .into_any_element(),
                        updater::UpdateState::UpToDate => h_flex()
                            .id("settings-check-updates")
                            .gap_2()
                            .items_center()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.check_for_updates(cx);
                                cx.stop_propagation();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child("Up to date · Check again"),
                            )
                            .into_any_element(),
                        updater::UpdateState::Error(_) => h_flex()
                            .id("settings-check-updates")
                            .gap_2()
                            .items_center()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.check_for_updates(cx);
                                cx.stop_propagation();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(tag_ink("rose"))
                                    .child("Update failed · Retry"),
                            )
                            .into_any_element(),
                        updater::UpdateState::Idle => h_flex()
                            .id("settings-check-updates")
                            .gap_2()
                            .items_center()
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.check_for_updates(cx);
                                cx.stop_propagation();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .hover(|this| this.text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.85)))
                                    .child("Check for updates"),
                            )
                            .into_any_element(),
                    })
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(format!(
                                "v{} · Stored on this device.",
                                updater::CURRENT_VERSION
                            )),
                    ),
            );

        let section_body: gpui_kit::AnyElement = match self.settings_tab {
            1 => self.settings_audio_section(cx, &theme),
            2 => self.settings_tags_section(window, cx, &theme),
            3 => self.settings_shortcut_section(cx, &theme),
            _ => self.settings_profile_section(window, cx, &theme),
        };

        let main = v_flex()
            .id("settings-main")
            .flex_1()
            .min_w_0()
            .h_full()
            .on_click(cx.listener(|this, _, _, cx| {
                if this.audio_dropdown.is_some() {
                    this.audio_dropdown = None;
                    cx.notify();
                }
            }))
            .child(
                h_flex()
                    .justify_between()
                    .items_center()
                    .w_full()
                    .px_6()
                    .pt_5()
                    .pb_4()
                    .border_b_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.06))
                    .child(
                        div()
                            .text_xl()
                            .font_semibold()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.95))
                            .child(active_label.to_string()),
                    )
                    .child(
                        div()
                            .id("settings-modal-close")
                            .size(px(36.))
                            .flex_shrink_0()
                            .rounded_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .hover(|this| this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07)))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.settings_open = false;
                                this.tag_modal_open = false;
                                this.tag_editing = None;
                                cx.notify();
                                cx.stop_propagation();
                            }))
                            .child(huge_icon(
                                "cancel",
                                21.,
                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                            )),
                    ),
            )
            .child(div().px(px(24.)).child(self.banners(&theme)))
            .child(
                div()
                    .relative()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(
                        div()
                            .id("settings-modal-scroll")
                            .absolute()
                            .top_0()
                            .left_0()
                            .right_0()
                            .bottom_0()
                            .overflow_y_scroll()
                            .track_scroll(&self.settings_scroll)
                            .child(
                                div()
                                    .px(px(24.))
                                    .pt(px(20.))
                                    .pb(px(24.))
                                    .child(section_body),
                            ),
                    )
                    .child(scroll_bar(&self.settings_scroll)),
            );

        div()
            .absolute()
            .inset_0()
            .capture_any_mouse_down({
                let root_focus = self.root_focus.clone();
                move |_, window, cx| {
                    window.focus(&root_focus, cx);
                }
            })
            .flex()
            .items_center()
            .justify_center()
            .child(
                div()
                    .id("settings-modal")
                    .occlude()
                    .relative()
                    .capture_any_mouse_down(cx.listener(|this, _, _, _| {
                        this.modal_input_press = false;
                    }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            if !this.modal_input_press {
                                window.focus(&this.root_focus, cx);
                            }
                            this.modal_input_press = false;
                        }),
                    )
                    .w(px(panel_w))
                    .h(px(panel_h))
                    .rounded(px(20.))
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.07, 1.0))
                    .shadow_lg()
                    .overflow_hidden()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(h_flex().h_full().child(sidebar).child(main))
                    .child(
                        if self.settings_tab == 2 && self.tag_modal_open {
                            self.tag_create_modal(window, cx, &theme)
                        } else {
                            div().into_any_element()
                        },
                    ),
            )
            .into_any_element()
    }

    /// Bottom-center success toast (export feedback). Auto-expires
    /// in the poll loop after 4 seconds.
    fn toast_overlay(
        &self,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let Some((title, body, _)) = self.toast.clone() else {
            return div().into_any_element();
        };
        div()
            .absolute()
            .left_0()
            .right_0()
            .bottom(px(24.))
            .flex()
            .justify_center()
            .child(
                h_flex()
                    .gap_3()
                    .items_center()
                    .px_4()
                    .py_3()
                    .rounded(px(20.))
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.09))
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.13, 1.0))
                    .shadow_lg()
                    .occlude()
                    .child(
                        div()
                            .size(px(28.))
                            .flex_shrink_0()
                            .rounded_full()
                            .bg(gpui_kit::hsla(0.357, 0.72, 0.48, 0.16))
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(huge_icon(
                                "check",
                                15.,
                                gpui_kit::hsla(0.357, 0.72, 0.55, 1.0),
                            )),
                    )
                    .child(
                        v_flex()
                            .child(
                                div()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.95))
                                    .child(title),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(body),
                            ),
                    )
                    .with_animation(
                        "toast-card",
                        Animation::new(Duration::from_millis(200))
                            .with_easing(gpui::ease_out_quint()),
                        |this, delta| this.opacity(delta),
                    ),
            )
            .into_any_element()
    }

    /// Confirmation modal, copied from the Stepwise UI Modal in
    /// its destructive, left-aligned variant: alert badge beside
    /// the title, left-aligned description, auto-width Cancel
    /// (soft) and Delete (destructive) at the trailing edge.
    /// Scrim click cancels.
    fn confirm_modal(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        let theme = theme.clone();
        let Some(state) = &self.confirm else {
            return div().into_any_element();
        };
        let (title, body, action_label) = match state.kind {
            ConfirmKind::Tag => (
                "Delete tag?".to_string(),
                format!(
                    "“{}” will be permanently deleted, along with its place on every meeting.",
                    state.title
                ),
                "Delete tag".to_string(),
            ),
            ConfirmKind::Meeting => (
                "Delete meeting?".to_string(),
                format!(
                    "“{}” and its transcript will be permanently deleted. This cannot be undone.",
                    state.title
                ),
                "Delete meeting".to_string(),
            ),
            ConfirmKind::Meetings => (
                format!("Delete {} meetings?", state.ids.len()),
                format!(
                    "{} meetings and their transcripts will be permanently deleted. This cannot be undone.",
                    state.ids.len()
                ),
                format!("Delete {} meetings", state.ids.len()),
            ),
        };
        // Stepwise dark tokens: --danger #f27a8c, panel zinc-900.
        let danger = gpui_kit::hsla(0.975, 0.78, 0.71, 1.0);
        div()
            .id("confirm-backdrop")
            .absolute()
            .inset_0()
            .bg(gpui_kit::hsla(0.0, 0.0, 0.0, 0.45))
            .flex()
            .items_center()
            .justify_center()
            .occlude()
            .on_click(cx.listener(|this, _, _, cx| {
                this.cancel_confirm(cx);
            }))
            .child(
                v_flex()
                    .id("confirm-panel")
                    .w(px(400.))
                    .pt(px(20.))
                    .px_6()
                    .pb_6()
                    .rounded(px(24.))
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 0.54, 0.23))
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.106, 1.0))
                    .shadow_lg()
                    .overflow_hidden()
                    .occlude()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .w_full()
                            .gap_3()
                            .items_center()
                            .child(
                                div()
                                    .size(px(40.))
                                    .flex_shrink_0()
                                    .rounded(px(14.))
                                    .bg(gpui_kit::hsla(0.975, 0.78, 0.71, 0.12))
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(huge_icon("trash", 24., danger)),
                            )
                            .child(
                                div()
                                    .text_lg()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.98))
                                    .child(title),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .mt_3()
                            .text_sm()
                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.63))
                            .child(body),
                    )
                    .child(
                        h_flex()
                            .w_full()
                            .justify_end()
                            .gap(px(10.))
                            .mt(px(28.))
                            .child(
                                div()
                                    .id("confirm-cancel")
                                            .h(px(36.))
                                            .px(px(14.))
                                            .rounded(px(18.))
                                            .border_1()
                                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
                                            .bg(gpui_kit::hsla(0.0, 0.0, 0.15, 1.0))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .cursor_pointer()
                                            .text_sm()
                                            .font_medium()
                                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.89))
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.0, 0.0, 0.21, 1.0))
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.cancel_confirm(cx);
                                                cx.stop_propagation();
                                            }))
                                            .child("Cancel"),
                            )
                            .child(
                                div()
                                    .id("confirm-delete")
                                            .h(px(36.))
                                            .px(px(14.))
                                            .rounded(px(18.))
                                            .border_1()
                                            .border_color(gpui_kit::hsla(0.0, 0.0, 0.0, 0.35))
                                            .bg(gpui_kit::hsla(0.958, 0.78, 0.50, 1.0))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .cursor_pointer()
                                            .text_sm()
                                            .font_medium()
                                            .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.962, 0.80, 0.43, 1.0))
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.apply_confirm_delete(cx);
                                                cx.stop_propagation();
                                            }))
                                            .child(action_label),
                            ),
                    )
                    .with_animation(
                        "confirm-card",
                        Animation::new(Duration::from_millis(200))
                            .with_easing(gpui::ease_out_quint()),
                        |this, delta| this.opacity(delta),
                    ),
            )
            .into_any_element()
    }

    /// Crop-photo modal shell: backdrop drags forward to the
    /// CropView entity (so drags re-render only the preview, not
    /// the whole window), plus header, zoom buttons, and actions.
    fn crop_modal(
        &self,
        cx: &mut Context<Self>,
        theme: &gpui_kit::component::Theme,
    ) -> gpui_kit::AnyElement {
        if !self.crop_open {
            return div().into_any_element();
        }
        let theme = theme.clone();
        div()
            .absolute()
            .inset_0()
            .bg(gpui_kit::hsla(0.0, 0.0, 0.0, 0.60))
            .flex()
            .items_center()
            .justify_center()
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                if let Some(view) = &this.crop_view {
                    let (x, y) = (
                        f32::from(event.position.x),
                        f32::from(event.position.y),
                    );
                    let pressed = event.pressed_button == Some(MouseButton::Left);
                    view.update(cx, |v, cx| v.drag_move(x, y, pressed, cx));
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    if let Some(view) = &this.crop_view {
                        view.update(cx, |v, cx| {
                            v.drag = None;
                            cx.notify();
                        });
                    }
                }),
            )
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    let dragging = this
                        .crop_view
                        .as_ref()
                        .is_some_and(|v| v.read(cx).drag.is_some());
                    if !this.crop_panel_press && !dragging {
                        this.cancel_crop(cx);
                    }
                    this.crop_panel_press = false;
                }),
            )
            .child(
                v_flex()
                    .id("crop-modal")
                    .occlude()
                    // Drag forwarding must live here, not only on the
                    // backdrop: the panel's occlude() hitbox stops the
                    // backdrop hitbox from counting as hovered anywhere
                    // over the panel, so backdrop mouse-move listeners
                    // never fire while dragging the photo.
                    .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                        if let Some(view) = &this.crop_view {
                            let (x, y) = (
                                f32::from(event.position.x),
                                f32::from(event.position.y),
                            );
                            let pressed = event.pressed_button == Some(MouseButton::Left);
                            view.update(cx, |v, cx| v.drag_move(x, y, pressed, cx));
                        }
                    }))
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            if let Some(view) = &this.crop_view {
                                view.update(cx, |v, cx| {
                                    v.drag = None;
                                    cx.notify();
                                });
                            }
                        }),
                    )
                    .capture_any_mouse_down(cx.listener(|this, _, _, _| {
                        this.crop_panel_press = true;
                    }))
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .w(px(420.))
                    .p_5()
                    .gap_4()
                    .rounded(px(20.))
                    .border_1()
                    .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.07, 1.0))
                    .shadow_lg()
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .w_full()
                            .child(
                                div()
                                    .text_lg()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.95))
                                    .child("Crop photo"),
                            )
                            .child(
                                div()
                                    .id("crop-close")
                                    .size(px(32.))
                                    .flex_shrink_0()
                                    .rounded_full()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .cursor_pointer()
                                    .hover(|this| {
                                        this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cancel_crop(cx);
                                        cx.stop_propagation();
                                    }))
                                    .child(huge_icon(
                                        "cancel",
                                        17.,
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .justify_center()
                            .child(match &self.crop_view {
                                Some(view) => view.clone().into_any_element(),
                                None => div().into_any_element(),
                            }),
                    )
                    .child(
                        h_flex()
                            .justify_between()
                            .items_center()
                            .w_full()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child("Drag to position. Scroll or pinch to zoom."),
                            )
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        div()
                                            .id("crop-zoom-out")
                                            .size(px(32.))
                                            .flex_shrink_0()
                                            .rounded_full()
                                            .border_1()
                                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .cursor_pointer()
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(view) = &this.crop_view {
                                                    let view = view.clone();
                                                    view.update(cx, |v, cx| {
                                                        v.zoom_by(0.85, cx)
                                                    });
                                                }
                                                cx.stop_propagation();
                                            }))
                                            .child(huge_icon(
                                                "zoom-out",
                                                16.,
                                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                                            )),
                                    )
                                    .child(
                                        div()
                                            .id("crop-zoom-in")
                                            .size(px(32.))
                                            .flex_shrink_0()
                                            .rounded_full()
                                            .border_1()
                                            .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                                            .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.04))
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .cursor_pointer()
                                            .hover(|this| {
                                                this.bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.08))
                                            })
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                if let Some(view) = &this.crop_view {
                                                    let view = view.clone();
                                                    view.update(cx, |v, cx| {
                                                        v.zoom_by(1.18, cx)
                                                    });
                                                }
                                                cx.stop_propagation();
                                            }))
                                            .child(huge_icon(
                                                "zoom-in",
                                                16.,
                                                gpui_kit::hsla(0.0, 0.0, 1.0, 0.72),
                                            )),
                                    ),
                            ),
                    )
                    .child(
                        h_flex()
                            .justify_end()
                            .gap_2()
                            .items_center()
                            .w_full()
                            .child(self.small_btn(
                                "crop-cancel".to_string(),
                                "Cancel".to_string(),
                                false,
                                cx,
                                |this, cx| {
                                    this.cancel_crop(cx);
                                },
                            ))
                            .child(
                                h_flex()
                                    .id("crop-use")
                                    .gap_2()
                                    .items_center()
                                    .h(px(38.))
                                    .px_4()
                                    .rounded_full()
                                    .bg(gpui_kit::hsla(0.357, 0.72, 0.42, 1.0))
                                    .cursor_pointer()
                                    .text_sm()
                                    .font_semibold()
                                    .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 1.0))
                                    .hover(|this| {
                                        this.bg(gpui_kit::hsla(0.357, 0.72, 0.48, 1.0))
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.confirm_crop(cx);
                                        cx.stop_propagation();
                                    }))
                                    .child(huge_icon(
                                        "check",
                                        16.,
                                        gpui_kit::hsla(0.0, 0.0, 1.0, 1.0),
                                    ))
                                    .child("Use photo"),
                            ),
                    ),
            )
            .into_any_element()
    }

    /// Identify an image by its magic bytes, not its filename:
    /// PNG, JPEG, WebP, BMP, or SVG. Returns the GPUI format and
    /// the extension to store the picture under.
    fn sniff_image_format(bytes: &[u8]) -> Option<(gpui_kit::ImageFormat, &'static str)> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some((gpui_kit::ImageFormat::Png, "png"))
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some((gpui_kit::ImageFormat::Jpeg, "jpg"))
        } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            Some((gpui_kit::ImageFormat::Webp, "webp"))
        } else if bytes.starts_with(b"BM") {
            Some((gpui_kit::ImageFormat::Bmp, "bmp"))
        } else {
            let head = &bytes[..bytes.len().min(1024)];
            let text = String::from_utf8_lossy(head);
            let trimmed = text.trim_start_matches('\u{feff}').trim_start();
            if trimmed.starts_with("<svg")
                || (trimmed.starts_with("<?xml") && text.contains("<svg"))
            {
                Some((gpui_kit::ImageFormat::Svg, "svg"))
            } else {
                None
            }
        }
    }

    /// Decode a profile picture file into a renderable image.
    /// Returns None for unreadable, oversized, or unsupported files.
    fn load_avatar_image(path: &std::path::Path) -> Option<Arc<gpui_kit::Image>> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() > 32 * 1024 * 1024 {
            return None;
        }
        let (format, _) = Self::sniff_image_format(&bytes)?;
        Some(Arc::new(gpui_kit::Image::from_bytes(format, bytes)))
    }

    /// Save the Profile page: display name plus any staged avatar
    /// change (new picture, preset, or removal). Nothing on this
    /// page applies until this runs.
    fn commit_profile_name(&mut self, cx: &mut Context<Self>) {
        let name = self.profile_name_input.read(cx).value().trim().to_string();
        self.profile_name = name.clone();
        if let Ok(conn) = store::open() {
            let _ = store::set_setting(&conn, "profile_name", &name);
        }
        // A staged new picture wins over a staged preset.
        let staged_image = match &self.profile_image_draft {
            Some(Some(img)) => Some(img.clone()),
            _ => None,
        };
        if let Some(img) = staged_image {
            let mut saved_ok = false;
            if let Some(bytes) = &self.profile_image_draft_bytes {
                let dir = store::data_dir();
                let _ = std::fs::create_dir_all(&dir);
                let dest = dir.join("profile-pic.png");
                if std::fs::write(&dest, bytes).is_ok() {
                    if let Ok(conn) = store::open() {
                        let _ = store::set_setting(
                            &conn,
                            "profile_image",
                            &dest.to_string_lossy(),
                        );
                        let _ = store::set_setting(&conn, "profile_preset", "");
                    }
                    saved_ok = true;
                }
            } else if let Some(src) = &self.profile_image_draft_src {
                let ext = std::fs::read(src)
                    .ok()
                    .and_then(|b| Self::sniff_image_format(&b).map(|(_, e)| e.to_string()))
                    .unwrap_or_else(|| {
                        src.extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("png")
                            .to_ascii_lowercase()
                    });
                let dir = store::data_dir();
                let _ = std::fs::create_dir_all(&dir);
                let dest = dir.join(format!("profile-pic.{}", ext));
                if std::fs::copy(src, &dest).is_ok() {
                    if let Ok(conn) = store::open() {
                        let _ = store::set_setting(
                            &conn,
                            "profile_image",
                            &dest.to_string_lossy(),
                        );
                        let _ = store::set_setting(&conn, "profile_preset", "");
                    }
                    saved_ok = true;
                }
            }
            if saved_ok {
                self.profile_image = Some(img);
                self.profile_preset = None;
                self.profile_image_draft = None;
                self.profile_image_draft_src = None;
                self.profile_image_draft_bytes = None;
                self.profile_preset_draft = None;
            } else {
                self.status_msg =
                    Some("Could not save that image. Your other changes were saved.".to_string());
                cx.notify();
                return;
            }
        } else if let Some(preset) = self.profile_preset_draft.take() {
            // A preset (or neutral) replaces any saved picture.
            if let Ok(conn) = store::open() {
                if let Some(path) = store::get_setting(&conn, "profile_image") {
                    let _ = std::fs::remove_file(path);
                    let _ = store::set_setting(&conn, "profile_image", "");
                }
                let _ = store::set_setting(&conn, "profile_preset", preset.as_deref().unwrap_or(""));
            }
            self.profile_image = None;
            self.profile_preset = preset;
            self.profile_image_draft = None;
            self.profile_image_draft_src = None;
        } else if self.profile_image_draft.is_some() {
            // Staged picture removal only.
            if let Ok(conn) = store::open() {
                if let Some(path) = store::get_setting(&conn, "profile_image") {
                    let _ = std::fs::remove_file(path);
                    let _ = store::set_setting(&conn, "profile_image", "");
                }
            }
            self.profile_image = None;
            self.profile_image_draft = None;
            self.profile_image_draft_src = None;
        }
        self.status_msg = Some("Profile saved.".to_string());
        cx.notify();
    }

    /// The avatar the Profile page preview shows: staged changes
    /// first, then the saved picture/preset.
    fn effective_avatar(&self) -> (Option<Arc<gpui_kit::Image>>, Option<String>) {
        let preset = match &self.profile_preset_draft {
            Some(draft) => draft.clone(),
            None => self.profile_preset.clone(),
        };
        match &self.profile_image_draft {
            Some(Some(img)) => (Some(img.clone()), None),
            Some(None) => (None, preset),
            None => match &self.profile_image {
                Some(img) => (Some(img.clone()), None),
                None => (None, preset),
            },
        }
    }

    /// Stage removal of whatever avatar is currently effective
    /// (applied on Save profile).
    fn stage_remove_avatar(&mut self, cx: &mut Context<Self>) {
        self.profile_image_draft = Some(None);
        self.profile_image_draft_src = None;
        self.profile_image_draft_bytes = None;
        self.profile_preset_draft = Some(None);
        cx.notify();
    }

    /// Open the system file picker for a profile picture and adopt
    /// the chosen image (copied into the data dir, kept local).
    fn pick_profile_image(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Choose a profile picture".into()),
        });
        cx.spawn(async move |this, cx| {
            let picked = rx.await;
            if let Ok(Ok(Some(paths))) = picked {
                if let Some(src) = paths.into_iter().next() {
                    this.update(cx, |state, cx| {
                        state.stage_profile_image(src, cx);
                    })
                    .ok();
                }
            }
        })
        .detach();
    }

    /// Stage a chosen picture. Raster images open the crop modal
    /// first (the crop is staged on confirm); SVGs cannot be
    /// pixel-cropped here, so they stage directly.
    fn stage_profile_image(&mut self, src: std::path::PathBuf, cx: &mut Context<Self>) {
        let bytes = match std::fs::read(&src) {
            Ok(b) => b,
            Err(_) => {
                self.status_msg = Some(
                    "Could not read that file. It may no longer be available.".to_string(),
                );
                cx.notify();
                return;
            }
        };
        if bytes.len() > 32 * 1024 * 1024 {
            self.status_msg = Some("That image is larger than 32 MB.".to_string());
            cx.notify();
            return;
        }
        match Self::sniff_image_format(&bytes) {
            Some((format, _)) => {
                if matches!(format, gpui_kit::ImageFormat::Svg) {
                    let arc = Arc::new(gpui_kit::Image::from_bytes(format, bytes));
                    self.profile_image_draft = Some(Some(arc));
                    self.profile_image_draft_src = Some(src);
                    self.profile_image_draft_bytes = None;
                } else {
                    match image::load_from_memory(&bytes) {
                        Ok(img) if img.width() > 0 && img.height() > 0 => {
                            self.crop_bytes = Some(bytes);
                            self.crop_view = Some(cx.new(|_| CropView::new(img)));
                            self.crop_open = true;
                        }
                        _ => {
                            let arc = Arc::new(gpui_kit::Image::from_bytes(format, bytes));
                            self.profile_image_draft = Some(Some(arc));
                            self.profile_image_draft_src = Some(src);
                            self.profile_image_draft_bytes = None;
                        }
                    }
                }
            }
            None => {
                self.status_msg = Some(
                    "Unsupported image format. Use PNG, JPG, WebP, BMP, or SVG.".to_string(),
                );
            }
        }
        cx.notify();
    }

    /// Apply the crop modal's framing: crop the square, resize to
    /// 512px, and stage the PNG for Save profile.
    fn confirm_crop(&mut self, cx: &mut Context<Self>) {
        self.crop_open = false;
        let Some(bytes) = self.crop_bytes.take() else {
            self.crop_view = None;
            cx.notify();
            return;
        };
        let view_state = self.crop_view.take().map(|view| {
            let state = view.read(cx);
            (state.offset, state.zoom, state.preview.clone())
        });
        let Some((offset, zoom, preview)) = view_state else {
            cx.notify();
            return;
        };
        cx.drop_image(preview, None);
        let Ok(img) = image::load_from_memory(&bytes) else {
            cx.notify();
            return;
        };
        // Use the shared crop/letterbox builder so confirm matches the
        // preview in both zoomed-in cover and zoomed-out letterbox modes.
        let cropped = build_crop_preview(
            &img,
            zoom,
            offset,
            512,
            image::imageops::FilterType::Lanczos3,
        );
        let mut png = Vec::new();
        if cropped
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .is_err()
        {
            cx.notify();
            return;
        }
        self.profile_image_draft = Some(Some(Arc::new(gpui_kit::Image::from_bytes(
            gpui_kit::ImageFormat::Png,
            png.clone(),
        ))));
        self.profile_image_draft_bytes = Some(png);
        self.profile_image_draft_src = None;
        cx.notify();
    }

    /// Abandon the crop modal without staging anything.
    fn cancel_crop(&mut self, cx: &mut Context<Self>) {
        self.crop_open = false;
        self.crop_bytes = None;
        if let Some(view) = self.crop_view.take() {
            let preview = view.read(cx).preview.clone();
            cx.drop_image(preview, None);
        }
        cx.notify();
    }

    /// One preset-picker circle (neutral when `key` is `None`).
    /// Clicking only stages the choice; Save profile applies it.
    fn preset_swatch(
        &self,
        key: Option<&str>,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let (eff_image, eff_preset) = self.effective_avatar();
        let selected = match key {
            None => eff_preset.is_none() && eff_image.is_none(),
            Some(k) => eff_preset.as_deref() == Some(k) && eff_image.is_none(),
        };
        let (bg, _) = match key {
            None => (gpui_kit::hsla(0.0, 0.0, 1.0, 0.07), gpui_kit::hsla(0.0, 0.0, 1.0, 0.55)),
            Some(k) => preset_colors(k),
        };
        let id = match key {
            None => "profile-preset-none".to_string(),
            Some(k) => format!("profile-preset-{k}"),
        };
        let key_owned: Option<String> = key.map(|k| k.to_string());
        // One shared avatar path (sections 79/81): the swatch is a
        // bordered circle whose child is avatar_circle sized to
        // the CONTENT box (44 - 2*ring), never the outer 44px —
        // a full-size child overflows the inset clip asymmetrically.
        let ring = if selected { 2.0 } else { 1.0 };
        div()
            .id(id)
            .size(px(44.))
            .flex_shrink_0()
            .rounded_full()
            .overflow_hidden()
            .bg(bg)
            .border(px(ring))
            .border_color(if selected {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.90)
            } else {
                gpui_kit::hsla(0.0, 0.0, 1.0, 0.12)
            })
            .cursor_pointer()
            .on_click(cx.listener(move |this, _, _, cx| {
                this.profile_preset_draft = Some(key_owned.clone());
                // A preset replaces any picture, saved or staged.
                if this.profile_image_draft.is_some() || this.profile_image.is_some() {
                    this.profile_image_draft = Some(None);
                    this.profile_image_draft_src = None;
                    this.profile_image_draft_bytes = None;
                }
                cx.notify();
                cx.stop_propagation();
            }))
            .child(Self::avatar_circle(44.0 - ring * 2.0, None, key, ""))
            .into_any_element()
    }

    /// One- or two-letter initials for the fallback avatar.
    fn initials_of(name: &str) -> String {
        let mut initials = String::new();
        for word in name.split_whitespace().take(2) {
            if let Some(c) = word.chars().next() {
                initials.push(c.to_ascii_uppercase());
            }
        }
        initials
    }

    fn profile_initials(&self) -> String {
        Self::initials_of(&self.profile_name)
    }

    /// Circular avatar from explicit parts: picture, else preset,
    /// else neutral initials/glyph. Used for the saved avatar
    /// (sidebar) and the staged preview (Profile page).
    fn avatar_circle(
        size: f32,
        image: Option<&Arc<gpui_kit::Image>>,
        preset: Option<&str>,
        initials: &str,
    ) -> gpui_kit::AnyElement {
        if let Some(image) = image {
            div()
                .size(px(size))
                .flex_shrink_0()
                .rounded_full()
                .overflow_hidden()
                .border_1()
                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                .child(
                    img(image.clone())
                        .size_full()
                        .aspect_square()
                        .rounded_full()
                        .object_fit(ObjectFit::Cover),
                )
                .into_any_element()
        } else if let Some(image) = preset.and_then(avatar_image) {
            // Preset art fills the circle edge-to-edge by design
            // (section 81: inset padding only showed the dark page
            // as an ugly ring). size_full keeps the img inside the
            // bordered content box (section 79).
            div()
                .size(px(size))
                .flex_shrink_0()
                .rounded_full()
                .overflow_hidden()
                .border_1()
                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                .child(
                    img(image)
                        .size_full()
                        .aspect_square()
                        .rounded_full()
                        .object_fit(ObjectFit::Cover),
                )
                .into_any_element()
        } else if let Some(key) = preset {
            let (bg, fg) = preset_colors(key);
            div()
                .size(px(size))
                .flex_shrink_0()
                .rounded_full()
                .border_1()
                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.12))
                .bg(bg)
                .flex()
                .items_center()
                .justify_center()
                .child(huge_icon("user", size * 0.52, fg))
                .into_any_element()
        } else {
            div()
                .size(px(size))
                .flex_shrink_0()
                .rounded_full()
                .border_1()
                .border_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.10))
                .bg(gpui_kit::hsla(0.0, 0.0, 1.0, 0.07))
                .flex()
                .items_center()
                .justify_center()
                .child(if initials.is_empty() {
                    huge_icon("user", size * 0.52, gpui_kit::hsla(0.0, 0.0, 1.0, 0.55))
                } else {
                    div()
                        .text_color(gpui_kit::hsla(0.0, 0.0, 1.0, 0.80))
                        .font_semibold()
                        .text_size(px((size * 0.34).max(11.0)))
                        .child(initials.to_string())
                        .into_any_element()
                })
                .into_any_element()
        }
    }

    /// The saved avatar (sidebar header): picture, preset, or
    /// neutral initials/glyph.
    fn profile_avatar(&self, size: f32) -> gpui_kit::AnyElement {
        Self::avatar_circle(
            size,
            self.profile_image.as_ref(),
            self.profile_preset.as_deref(),
            &self.profile_initials(),
        )
    }

    /// Open the new-tag modal with a clean name field, focused.
    fn open_tag_modal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tag_editing = None;
        self.tag_modal_open = true;
        self.settings_tag_input
            .update(cx, |state, cx| state.set_value(String::new(), window, cx));
        let handle = self.settings_tag_input.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    /// Open the tag modal prefilled to edit an existing tag.
    fn open_tag_edit_modal(&mut self, id: i64, window: &mut Window, cx: &mut Context<Self>) {
        let Some(info) = self.tags_list.iter().find(|t| t.id == id) else {
            return;
        };
        let (name, color, icon) = (
            info.name.clone(),
            info.color.clone(),
            info.icon.clone(),
        );
        self.tag_editing = Some(id);
        self.new_tag_color = color;
        self.new_tag_icon = icon;
        self.tag_modal_open = true;
        self.settings_tag_input.update(cx, |state, cx| {
            state.set_value(name, window, cx);
            state.select_all(window, cx);
        });
        let handle = self.settings_tag_input.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    /// Close the new-tag modal, discarding the typed name.
    fn close_tag_modal(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.tag_modal_open = false;
        self.tag_editing = None;
        self.settings_tag_input
            .update(cx, |state, cx| state.set_value(String::new(), window, cx));
        cx.notify();
    }

    /// Create a tag from the Settings input (Enter path), clear it.
    fn commit_settings_tag(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = self.settings_tag_input.read(cx).value().trim().to_string();
        if name.is_empty() {
            return;
        }
        if let Ok(conn) = store::open() {
            match self.tag_editing {
                Some(id) => {
                    if store::update_tag_with_style(
                        &conn,
                        id,
                        &name,
                        &self.new_tag_color,
                        &self.new_tag_icon,
                    )
                    .is_err()
                    {
                        self.status_msg =
                            Some("A tag with that name already exists.".to_string());
                        cx.notify();
                        return;
                    }
                }
                None => {
                    let _ = store::create_tag_with_style(
                        &conn,
                        &name,
                        &self.new_tag_color,
                        &self.new_tag_icon,
                    );
                }
            }
        }
        self.settings_tag_input
            .update(cx, |state, cx| state.set_value(String::new(), window, cx));
        let was_editing = self.tag_editing.is_some();
        self.tag_editing = None;
        self.tag_modal_open = false;
        self.status_msg = Some(format!(
            "Tag “{name}” {}.",
            if was_editing { "updated" } else { "saved" }
        ));
        self.reload_meetings();
        cx.notify();
    }

    /// Persist a new shortcut and apply it to GNOME immediately.
    fn apply_shortcut_change(&mut self, shortcut: String) {
        self.shortcut = shortcut.clone();
        self.shortcut_capturing = None;
        save_shortcut(&shortcut);
        let applied = apply_shortcut_gsettings(&shortcut);
        self.status_msg = Some(if applied {
            format!("Shortcut set to {}.", shortcut_label(&shortcut))
        } else {
            format!(
                "Shortcut saved as {} (shortcut.txt), but GNOME could not be updated — \
                 the background watcher will retry.",
                shortcut_label(&shortcut)
            )
        });
    }

    /// Persist the auto-detect toggle (SQLite + watcher mirror).
    /// ON respawns the watcher if it is not running; OFF makes the
    /// watcher exit within one poll (it re-checks every poll).
    fn apply_auto_detect_change(&mut self, on: bool) {
        self.auto_detect_meetings = on;
        if let Ok(conn) = store::open() {
            let _ = store::set_auto_detect_enabled(&conn, on);
        }
        save_auto_detect(on);
        if on {
            ensure_watcher_running();
        }
        self.status_msg = Some(if on {
            "Auto-detect meetings on. The watcher prompts when a meeting seems live.".into()
        } else {
            "Auto-detect meetings off. The background watcher will exit.".into()
        });
    }

    /// Re-enumerate system-audio targets; drop a vanished selection.
    fn refresh_sys_sources(&mut self) {
        self.sys_sources = audio::list_system_sources();
        self.sys_default = audio::default_system_target();
        if let Some(sel) = &self.selected_sys {
            if !self.sys_sources.iter().any(|m| &m.serial == sel) {
                self.selected_sys = None;
                save_selected_sys(&None);
            }
        }
    }

    /// Display name for the system-audio row.
    fn sys_hint(&self) -> String {
        if let Some(sel) = &self.selected_sys {
            if let Some(m) = self.sys_sources.iter().find(|m| &m.serial == sel) {
                return m.description.clone();
            }
        }
        if let Some(def) = &self.sys_default {
            if let Some(m) = self.sys_sources.iter().find(|m| &m.serial == def) {
                return m.description.clone();
            }
        }
        self.devices.1.clone()
    }

    /// Re-enumerate microphone sources; drop a persisted selection
    /// whose device has disappeared.
    fn refresh_mic_sources(&mut self) {
        self.mic_sources = audio::list_mic_sources();
        self.mic_default = audio::default_source_target();
        if let Some(sel) = &self.selected_mic {
            if !self.mic_sources.iter().any(|m| &m.serial == sel) {
                self.selected_mic = None;
                save_selected_mic(&None);
            }
        }
    }

    /// Display name for the microphone row: the selected source, else
    /// the system default source name.
    fn mic_hint(&self) -> String {
        if let Some(sel) = &self.selected_mic {
            if let Some(m) = self.mic_sources.iter().find(|m| &m.serial == sel) {
                return m.description.clone();
            }
        }
        if let Some(def) = &self.mic_default {
            if let Some(m) = self.mic_sources.iter().find(|m| &m.serial == def) {
                return m.description.clone();
            }
        }
        self.devices.0.clone()
    }

    /// Microphone selector chips (Default + enumerated sources +
    /// Refresh). Changes apply to the next recording and persist
    /// across launches; inert while recording.
    /// Begin inline rename of the open meeting: seed the shared input
    /// with the current title, select its text, and focus it.
    fn start_rename(&mut self, id: i64, window: &mut Window, cx: &mut Context<Self>) {
        let Some(meeting) = self.meetings.iter().find(|m| m.id == id) else {
            return;
        };
        let title = meeting.title.clone();
        self.editing = Some(id);
        self.rename_input.update(cx, |state, cx| {
            state.set_value(title, window, cx);
            state.select_all(window, cx);
        });
        let handle = self.rename_input.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
        cx.notify();
    }

    /// Commit the pending rename (Enter or the tick button).
    /// Clicking away does not commit (see the rename subscription);
    /// Escape and the cross button cancel instead. Blank titles
    /// keep the old name; the store enforces the same rule.
    /// No-op when nothing is being edited.
    fn commit_rename(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.editing.take() else {
            return;
        };
        let title = self.rename_input.read(cx).value().trim().to_string();
        if !title.is_empty() {
            if let Ok(conn) = store::open() {
                let _ = store::rename_meeting(&conn, id, &title);
            }
            self.reload_meetings();
        }
        cx.notify();
    }

    /// Abandon the pending rename without saving (Escape).
    fn cancel_rename(&mut self, cx: &mut Context<Self>) {
        if self.editing.take().is_some() {
            cx.notify();
        }
    }

}

impl Render for AppView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let radii = window_corner_radii(window, cx);
        window.set_client_corner_radii(radii);
        div()
            .id("root-frame")
            .track_focus(&self.root_focus)
            .capture_any_mouse_down({
                let root_focus = self.root_focus.clone();
                move |_, window, cx| {
                    window.focus(&root_focus, cx);
                }
            })
            .relative()
            .size_full()
            .overflow_hidden()
            .rounded_tl(radii.top_left)
            .rounded_tr(radii.top_right)
            .rounded_bl(radii.bottom_left)
            .rounded_br(radii.bottom_right)
            .child(
                v_flex()
                    .size_full()
                    .text_color(theme.foreground)
                    .rounded_tl(radii.top_left)
                    .rounded_tr(radii.top_right)
                    .rounded_bl(radii.bottom_left)
                    .rounded_br(radii.bottom_right)
            .child(
                div()
                    .id("titlebar-zone")
                    .w_full()
                    .h(px(34.))
                    .child(
                        {
                            TitleBar::new().window_controls(false).child(
                                h_flex()
                                    .items_center()
                                    .gap_2()
                                    .w_full()
                                    .pr_3()
                                    .child(
                                        div()
                                            .flex_1()
                                            .text_sm()
                                            .text_color(theme.muted_foreground)
                                            .child("OpenDialogue"),
                                    )
                                    .child(
                                        div()
                                            .id("win-minimize")
                                            .size(px(12.))
                                            .rounded_full()
                                            .cursor_pointer()
                                            .bg(gpui_kit::hsla(0.125, 1.0, 0.585, 1.0))
                                            .on_click(cx.listener(|_, _, window, _| {
                                                window.minimize_window();
                                            })),
                                    )
                                    .child(
                                        div()
                                            .id("win-zoom")
                                            .size(px(12.))
                                            .rounded_full()
                                            .cursor_pointer()
                                            .bg(gpui_kit::hsla(0.36, 0.72, 0.52, 1.0))
                                            .on_click(cx.listener(|_, _, window, _| {
                                                window.zoom_window();
                                            })),
                                    )
                                    .child(
                                        div()
                                            .id("win-close")
                                            .size(px(12.))
                                            .rounded_full()
                                            .cursor_pointer()
                                            .bg(gpui_kit::hsla(0.005, 1.0, 0.65, 1.0))
                                            .on_click(cx.listener(|_, _, window, _| {
                                                window.remove_window();
                                            })),
                                    ),
                            )
                            .into_any_element()
                        },
                    ),
            )
                    .child(
                        div()
                            .flex_1()
                            // Without min_h_0 this area's automatic minimum
                            // height is its tallest item's content height,
                            // so the scroll areas inside the views grow with
                            // the transcript instead of shrinking to the
                            // window. GPUI then computes max_offset = 0 and
                            // wheel scrolling does nothing.
                            .min_h_0()
                            .w_full()
                            .child(match self.view {
                                View::Home => self.home_view(window, cx, f32::from(window.viewport_size().height)),
                                View::Transcript(id) => self.transcript_view(window, id, cx),
                                View::Settings => self.settings_view(window, cx),
                            }),
                    ),
            )
            .child(if self.settings_open {
                div()
                    .id("settings-overlay")
                    .absolute()
                    .inset_0()
                    .bg(gpui_kit::hsla(0.0, 0.0, 0.0, 0.55))
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(self.settings_modal(cx, &theme, window))
            .child(self.crop_modal(cx, &theme))
            .child(if self.sort_menu.is_some() {
                div()
                    .id("sort-overlay")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.sort_menu = None;
                            cx.notify();
                        }),
                    )
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(self.sort_menu_panel(cx, &theme, window))
            .child(if matches!(self.view, View::Home) {
                self.group_action_overlay(cx, &theme)
            } else {
                div().into_any_element()
            })
            .child(if self.editing_speaker.is_some() {
                div()
                    .id("speaker-editor-catcher")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.editing_speaker = None;
                            this.speaker_edit_avatar = None;
                            cx.notify();
                        }),
                    )
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(if self.expanded_tags_for.is_some() {
                div()
                    .id("tags-popover-catcher")
                    .absolute()
                    .inset_0()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.expanded_tags_for = None;
                            this.tag_popover_creating = false;
                            cx.notify();
                        }),
                    )
                    .into_any_element()
            } else {
                div().into_any_element()
            })
            .child(self.toast_overlay(&theme))
            .child(self.confirm_modal(cx, &theme))

    }
}

/// Lower idle RSS: return freed heap top space sooner and cap
/// glibc per-thread arenas (the GPUI executor keeps a dozen
/// threads whose arenas otherwise each retain a top chunk).
/// Equivalent to `MALLOC_TRIM_THRESHOLD_=65536 MALLOC_ARENA_MAX=2`,
/// measured at ~4 MB lower idle RSS; no-op off glibc/Linux.
#[cfg(target_os = "linux")]
fn tune_malloc() {
    // SAFETY: `mallopt` takes the documented glibc parameter
    // constants (-1 = M_TRIM_THRESHOLD, -8 = M_ARENA_MAX) and
    // plain integer values; it is safe to call at any time.
    unsafe extern "C" {
        fn mallopt(param: i32, value: i32) -> i32;
    }
    unsafe {
        mallopt(-1, 64 * 1024);
        mallopt(-8, 2);
    }
}

/// Release completely-free heap space at the top of the main arena
/// back to the OS. Called once a few seconds after startup, once
/// font scan / first-frame shader and image work has settled.
#[cfg(target_os = "linux")]
fn trim_malloc() {
    // SAFETY: `malloc_trim(0)` is the standard glibc call to
    // release free top-of-heap memory; safe at any time.
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
fn trim_malloc() {}

/// Ranges of clean, read-only file-backed mappings worth
/// reclaiming at idle: the executable's text/rodata, shared
/// libraries, and font files. Pure parser over `/proc/self/smaps`
/// text so it can be unit-tested without a live process.
///
/// A range qualifies when it is file-backed (path is the exe, a
/// shared library, or a font file), not writable, at least 64 KiB,
/// and has no dirty pages — such pages hold exactly the file's
/// bytes, so dropping them loses nothing and the kernel re-faults
/// them from the page cache on next access.
#[cfg(target_os = "linux")]
fn clean_file_ranges(smaps: &str, exe: &std::path::Path) -> Vec<(usize, usize)> {
    fn is_reclaimable_path(path: &str, exe: &std::path::Path) -> bool {
        if path.is_empty() || path.starts_with('[') || path.starts_with("/dev/") {
            return false;
        }
        if std::path::Path::new(path) == exe {
            return true;
        }
        path.contains(".so") || path.ends_with(".ttf") || path.ends_with(".otf")
    }

    let mut ranges = Vec::new();
    let mut cur: Option<(usize, usize, bool, bool)> = None; // start, end, writable, path_ok
    let mut shared_dirty = 0u64;
    let mut private_dirty = 0u64;
    let mut flush = |cur: &Option<(usize, usize, bool, bool)>,
                     shared_dirty: u64,
                     private_dirty: u64,
                     ranges: &mut Vec<(usize, usize)>| {
        if let Some((start, end, writable, path_ok)) = *cur {
            if path_ok
                && !writable
                && shared_dirty == 0
                && private_dirty == 0
                && end - start >= 64 * 1024
            {
                ranges.push((start, end));
            }
        }
    };
    for line in smaps.lines() {
        let mut parts = line.split_whitespace();
        if let Some(range) = parts.next().filter(|r| r.contains('-')) {
            flush(&cur, shared_dirty, private_dirty, &mut ranges);
            shared_dirty = 0;
            private_dirty = 0;
            let mut se = range.split('-');
            let (Ok(start), Ok(end)) = (
                usize::from_str_radix(se.next().unwrap_or(""), 16),
                usize::from_str_radix(se.next().unwrap_or(""), 16),
            ) else {
                cur = None;
                continue;
            };
            let perms = parts.next().unwrap_or("");
            let path = parts.last().unwrap_or("");
            // smaps header: addr perms offset dev inode [pathname];
            // pathname may be absent (anonymous) — `parts.last()` then
            // lands on the inode, which never matches a path test.
            cur = Some((
                start,
                end,
                perms.as_bytes().get(1) == Some(&b'w'),
                is_reclaimable_path(path, exe),
            ));
            continue;
        }
        if line.starts_with("Shared_Dirty:") {
            shared_dirty = line.split_whitespace().nth(1).unwrap_or("0").parse().unwrap_or(0);
        } else if line.starts_with("Private_Dirty:") {
            private_dirty = line.split_whitespace().nth(1).unwrap_or("0").parse().unwrap_or(0);
        }
    }
    flush(&cur, shared_dirty, private_dirty, &mut ranges);
    ranges
}

/// Drop resident clean file-backed pages that startup faulted in
/// but idle rendering does not touch. Measured on this system:
/// wgpu enumerates adapters across the Vulkan and GL backends, so
/// every installed GPU driver (Mesa/llvmpipe, NVIDIA, Intel, ...)
/// gets its library text faulted in — roughly 120 MB of RSS here —
/// even though only the selected adapter renders. Those pages are
/// clean file copies: `MADV_DONTNEED` on a non-writable VMA with
/// zero dirty pages cannot lose data, and any page needed again
/// (a settings screen, a glyph, a shader compile) simply re-faults
/// from the page cache. Writable, anonymous, heap, stack, GPU
/// device, and shared-memory mappings are never touched.
#[cfg(target_os = "linux")]
fn reclaim_file_pages() {
    // SAFETY: `madvise` with MADV_DONTNEED (4) on the ranges from
    // `clean_file_ranges`, which are by construction non-writable
    // file mappings with no dirty pages. Dropping clean file pages
    // is always safe; the kernel re-reads them on demand.
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        return;
    };
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    for (start, end) in clean_file_ranges(&smaps, &exe) {
        // SAFETY: see above; ranges are page-aligned VMA bounds.
        unsafe {
            madvise(
                start as *mut std::ffi::c_void,
                end - start,
                4, // MADV_DONTNEED
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn reclaim_file_pages() {}

fn main() {
    #[cfg(target_os = "linux")]
    tune_malloc();
    let argv: Vec<String> = std::env::args().collect();
    let intents = parse_intent_args(&argv);
    if running_instance().is_some() {
        // A copy is already alive: leave an intent file for it and exit.
        let dir = store::data_dir();
        let _ = std::fs::create_dir_all(&dir);
        if intents.toggle_meeting {
            let _ = std::fs::write(toggle_path(), "toggle");
        }
        if intents.autostart_meeting {
            let _ = std::fs::write(start_path(), "start");
        }
        return;
    }
    if !claim_instance() {
        return;
    }
    AUTO_START.store(
        intents.toggle_meeting || intents.autostart_meeting,
        Ordering::Relaxed,
    );
    gpui_kit::application()
        .with_assets(assets::CombinedAssets::new())
        .run(move |cx| {
            gpui_kit::init(cx);
            Theme::change(ThemeMode::Dark, None, cx);
            Theme::update(cx, |theme| {
                theme.selection = gpui_kit::hsla(0.553, 0.93, 0.48, 0.35);
                theme.ring = gpui_kit::hsla(0.0, 0.0, 1.0, 0.35);
                // Darker title bar: sits closer to the page background
                // so the top boundary is a soft step, not a harsh line.
                theme.title_bar = gpui_kit::hsla(0.0, 0.0, 0.07, 1.0);
            });
            Theme::global_mut(cx).window_radius = px(16.);
            Theme::global_mut(cx).font_family = "SF Pro".into();
            let mut options = TitleBar::window_options();
            options.window_background = WindowBackgroundAppearance::Blurred;
            options.app_id = Some("opendialogue".to_string());
            gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| AppView::new(window, cx))
            })
            .detach_and_log_err(cx);
        });
}

#[cfg(test)]
mod tests {
    use crate::audio::Vad;
    use crate::{store, transcribe};

    #[test]
    fn hero_bg_asset_is_bundled_and_decodes() {
        assert!(crate::assets::hero_bg_image().is_some());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn clean_file_ranges_selects_only_clean_readonly_file_vmas() {
        let exe = std::path::Path::new("/tmp/opendialogue");
        let smaps = "\
00400000-00480000 r-xp 00000000 08:01 1                              /tmp/opendialogue
Rss:               8000 kB
Shared_Dirty:         0 kB
Private_Dirty:         0 kB
00480000-00490000 rw-p 00080000 08:01 1                              /tmp/opendialogue
Rss:                64 kB
Shared_Dirty:         0 kB
Private_Dirty:        64 kB
00490000-00510000 r--p 00000000 08:01 2                              /usr/lib/libLLVM.so.22
Rss:              2000 kB
Shared_Dirty:         0 kB
Private_Dirty:         0 kB
00510000-00520000 r--p 00000000 08:01 3                              /usr/lib/libfoo.so
Rss:                16 kB
Shared_Dirty:         0 kB
Private_Dirty:        16 kB
00520000-00540000 r--p 00000000 00:00 0
Rss:               128 kB
Shared_Dirty:         0 kB
Private_Dirty:         0 kB
00540000-00560000 r--p 00000000 08:01 4                              /dev/nvidiactl
Rss:               128 kB
Shared_Dirty:         0 kB
Private_Dirty:         0 kB
";
        // exe text (clean, r-x) and libLLVM rodata (clean, r--, >64KiB)
        // qualify; the writable exe segment, the dirty library, the
        // anonymous mapping, and the device mapping do not.
        assert_eq!(
            crate::clean_file_ranges(smaps, exe),
            vec![(0x400000, 0x480000), (0x490000, 0x510000)]
        );
    }

    #[test]
    fn page_items_ellipsis_only_when_hiding_more_than_one() {
        use crate::AppView;
        let n = |v: &[usize]| -> Vec<Option<usize>> {
            v.iter().map(|p| Some(*p)).collect()
        };
        // Four pages: every page shown from anywhere, no ellipsis.
        assert_eq!(AppView::page_items(4, 1), n(&[1, 2, 3, 4]));
        assert_eq!(AppView::page_items(4, 2), n(&[1, 2, 3, 4]));
        assert_eq!(AppView::page_items(4, 4), n(&[1, 2, 3, 4]));
        // Five pages from page 1: the ellipsis hides 3 and 4.
        assert_eq!(
            AppView::page_items(5, 1),
            vec![Some(1), Some(2), None, Some(5)]
        );
        // Middle of nine: ellipses on both sides hide multiple pages.
        assert_eq!(
            AppView::page_items(9, 5),
            vec![Some(1), None, Some(4), Some(5), Some(6), None, Some(9)]
        );
        // Near the end of six: the single hidden page 5 is filled in.
        assert_eq!(AppView::page_items(6, 3), n(&[1, 2, 3, 4, 5, 6]));
        assert_eq!(
            AppView::page_items(9, 7),
            vec![Some(1), None, Some(6), Some(7), Some(8), Some(9)]
        );
    }

    #[test]
    fn word_range_at_expands_to_word() {
        use crate::AppView;
        assert_eq!(AppView::word_range_at("hello brave world", 8), Some((6, 11)));
        assert_eq!(AppView::word_range_at("hello brave world", 16), Some((12, 17)));
        assert_eq!(AppView::word_range_at("don't stop", 1), Some((0, 5)));
        assert_eq!(AppView::word_range_at("hello, world", 5), Some((5, 6)));
        assert_eq!(AppView::word_range_at("hello world", 5), None);
        assert_eq!(AppView::word_range_at("hello", 5), Some((0, 5)));
        assert_eq!(AppView::word_range_at("", 0), None);
    }

    /// End-to-end: sample WAV -> VAD segmentation -> Whisper -> text.
    /// This is the same path live capture feeds, minus PipeWire itself
    /// (covered by the audio tests).
    #[test]
    fn image_format_sniffed_from_magic_bytes() {
        use crate::AppView;
        let ext = |b: &[u8]| AppView::sniff_image_format(b).map(|(_, e)| e);
        assert_eq!(ext(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0]), Some("png"));
        assert_eq!(ext(&[0xFF, 0xD8, 0xFF, 0xE0, 0]), Some("jpg"));
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&[0, 0, 0, 0]);
        webp.extend_from_slice(b"WEBP");
        assert_eq!(ext(&webp), Some("webp"));
        assert_eq!(ext(b"BM\0\0"), Some("bmp"));
        assert_eq!(ext(b"<svg xmlns=\"x\">"), Some("svg"));
        assert_eq!(ext(b"<?xml version=\"1.0\"?><svg>"), Some("svg"));
        // GIF is deliberately unsupported; junk and empty too.
        assert_eq!(ext(b"GIF89a"), None);
        assert_eq!(ext(&[]), None);
        assert_eq!(ext(b"not an image"), None);
    }

    #[test]
    fn crop_rect_centres_clamps_and_zooms() {
        use crate::crop_rect;
        // 200x100 source at zoom 1: cover scale = 360/100 = 3.6,
        // side = 100, centred x = (200-100)/2 = 50.
        assert_eq!(crop_rect(200, 100, 1.0, (-180.0, 0.0)), (50, 0, 100));
        // Portrait 100x200: side 100, centred y = 50.
        assert_eq!(crop_rect(100, 200, 1.0, (0.0, -180.0)), (0, 50, 100));
        // Square source at zoom 1 has no travel: any offset clamps to origin.
        assert_eq!(crop_rect(100, 100, 1.0, (-50.0, -50.0)), (0, 0, 100));
        // Zoom 2 on 200x100: scale 7.2, side 50. The centred
        // offset is (-540,-180), giving source centre (100,50)
        // -> x0 = 100-25 = 75, y0 = 50-25 = 25.
        assert_eq!(crop_rect(200, 100, 2.0, (-540.0, -180.0)), (75, 25, 50));
        // A partial offset truncates toward the origin as pixels.
        assert_eq!(crop_rect(200, 100, 2.0, (-460.0, -180.0)), (63, 25, 50));
        // Out-of-range offsets clamp to the edges.
        assert_eq!(crop_rect(200, 100, 1.0, (500.0, 500.0)), (0, 0, 100));
        assert_eq!(crop_rect(200, 100, 1.0, (-5000.0, -5000.0)), (100, 0, 100));
    }

    #[test]
    fn crop_preview_is_square_and_centred() {
        use crate::build_crop_preview;
        use image::{GenericImageView, Rgba};
        // 200x100 gradient: pixel (x, y) = [x, y, 0, 255] (scaled to u8 by position).
        let src = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_fn(200, 100, |x, y| {
            Rgba([(x % 256) as u8, (y % 256) as u8, 0, 255])
        }));
        let out = build_crop_preview(
            &src,
            1.0,
            (-180.0, 0.0),
            360,
            image::imageops::FilterType::Triangle,
        );
        assert_eq!((out.width(), out.height()), (360, 360));
        // Centre of the crop is source (100, 50).
        let c = out.get_pixel(180, 180);
        assert!((c[0] as i32 - 100).abs() <= 3, "centre R {c:?}");
        assert!((c[1] as i32 - 50).abs() <= 3, "centre G {c:?}");
        // Left edge centre maps near source x=50.
        let l = out.get_pixel(2, 180);
        assert!((l[0] as i32 - 51).abs() <= 4, "left R {l:?}");
    }

    #[test]
    fn crop_preview_letterboxes_when_zoomed_out() {
        use crate::build_crop_preview;
        use image::{GenericImageView, Rgba};
        // 200x100 source at fit zoom 0.5: display 360x180 centred
        // at offset (0, 90); bands above/below stay transparent.
        let src = image::DynamicImage::ImageRgba8(image::ImageBuffer::from_fn(200, 100, |x, y| {
            Rgba([(x % 256) as u8, (y % 256) as u8, 0, 255])
        }));
        let out = build_crop_preview(
            &src,
            0.5,
            (0.0, 90.0),
            360,
            image::imageops::FilterType::Triangle,
        );
        assert_eq!((out.width(), out.height()), (360, 360));
        assert_eq!(out.get_pixel(180, 10)[3], 0, "top letterbox band");
        assert_eq!(out.get_pixel(180, 350)[3], 0, "bottom letterbox band");
        assert_eq!(out.get_pixel(180, 180)[3], 255, "image band opaque");
        // Centre of the letterboxed image is still source (100, 50).
        let c = out.get_pixel(180, 180);
        assert!((c[0] as i32 - 100).abs() <= 3, "centre R {c:?}");
        assert!((c[1] as i32 - 50).abs() <= 3, "centre G {c:?}");
    }

    #[test]
    fn crop_drag_offset_moves_and_clamps() {
        use crate::drag_offset;
        // 200x100 at zoom 1, centred offset (-180, 0); press at
        // window (500, 400), move to (560, 400): +60 px of travel.
        assert_eq!(
            drag_offset((200, 100), 1.0, (500.0, 400.0), (-180.0, 0.0), (560.0, 400.0)),
            (-120.0, 0.0)
        );
        // Travel past the left edge clamps: display width 720 at
        // zoom 1, so x offset floor is 360 - 720 = -360.
        assert_eq!(
            drag_offset((200, 100), 1.0, (500.0, 400.0), (-180.0, 0.0), (-500.0, 400.0)),
            (-360.0, 0.0)
        );
        // Travel past the right edge clamps at 0.
        assert_eq!(
            drag_offset((200, 100), 1.0, (500.0, 400.0), (-180.0, 0.0), (1500.0, 400.0)),
            (0.0, 0.0)
        );
    }

    #[test]
    fn crop_zoom_keeps_centre_fixed() {
        use crate::{crop_rect, zoomed_offset};
        let (zoom, off) = zoomed_offset((200, 100), 1.0, (-180.0, 0.0), 2.0);
        assert_eq!((zoom, off), (2.0, (-540.0, -180.0)));
        // Centre source point stays (100, 50): x0 = 100 - 25.
        assert_eq!(crop_rect(200, 100, zoom, off), (75, 25, 50));
        // Zooming out fits the whole 2:1 source: min zoom 0.5, the
        // centre point (100, 50) stays centred at offset (0, 90).
        assert_eq!(
            zoomed_offset((200, 100), 1.0, (-180.0, 0.0), 0.5),
            (0.5, (0.0, 90.0))
        );
        // Square sources zoom out too (floor 0.35): centre fixed
        // at offset (90, 90) for zoom 0.5 on 100x100.
        assert_eq!(
            zoomed_offset((100, 100), 1.0, (0.0, 0.0), 0.5),
            (0.5, (90.0, 90.0))
        );
        // Letterbox-regime offsets clamp to [0, CROP_BOX-d].
        assert_eq!(
            crate::clamp_crop_offset(200, 100, 0.5, (-50.0, -50.0)),
            (0.0, 0.0)
        );
        assert_eq!(
            crate::clamp_crop_offset(200, 100, 0.5, (100.0, 300.0)),
            (0.0, 180.0)
        );
    }

    #[test]
    fn crop_preview_and_confirm_match_across_zooms() {
        use crate::{CROP_BOX, build_crop_preview, crop_display_dims, crop_preview_rgba};
        use image::{DynamicImage, GenericImageView, ImageBuffer, Rgba, imageops::FilterType};

        // Square source with an off-centre dark figure on white background.
        let sq = DynamicImage::ImageRgba8(ImageBuffer::from_fn(400, 400, |x, y| {
            if (120..360).contains(&x) && (80..380).contains(&y) {
                Rgba([20, 20, 20, 255])
            } else {
                Rgba([255, 255, 255, 255])
            }
        }));
        let dark_bounds = |img: &image::RgbaImage| -> (f32, f32, f32, f32) {
            let (w, h) = (img.width() as f32, img.height() as f32);
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            for (x, y, p) in img.enumerate_pixels() {
                if p[3] > 128 && p[0] < 100 {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
            (x0 as f32 / w, y0 as f32 / h, x1 as f32 / w, y1 as f32 / h)
        };

        for (zoom, off) in [
            (0.5_f32, (90.0_f32, 90.0_f32)),
            (0.5, (40.0, 120.0)),
            (0.998, (0.0, 0.0)),
            (1.0, (0.0, 0.0)),
            (1.8, (-180.0, -140.0)),
        ] {
            let (dw, dh, _) = crop_display_dims(400, 400, zoom);
            let resized = sq.resize_exact(
                (dw.round() as u32).max(1),
                (dh.round() as u32).max(1),
                FilterType::Triangle,
            );
            let prev = crop_preview_rgba(&resized, 400, 400, zoom, off, CROP_BOX as u32);
            assert_eq!((prev.width(), prev.height()), (360, 360), "zoom {zoom}");
            let conf = build_crop_preview(&sq, zoom, off, 512, FilterType::Lanczos3).to_rgba8();
            assert_eq!((conf.width(), conf.height()), (512, 512), "zoom {zoom}");

            if zoom < 0.99 {
                assert_eq!(prev.get_pixel(10, 10)[3], 0, "preview letterbox");
                assert_eq!(conf.get_pixel(14, 14)[3], 0, "confirm letterbox");
            }
            let pb = dark_bounds(&prev);
            let cb = dark_bounds(&conf);
            assert!(
                (pb.0 - cb.0).abs() <= 0.015
                    && (pb.1 - cb.1).abs() <= 0.015
                    && (pb.2 - cb.2).abs() <= 0.015
                    && (pb.3 - cb.3).abs() <= 0.015,
                "zoom {zoom} off {off:?}: preview {pb:?} vs confirm {cb:?}"
            );
        }

        // Landscape zoomed-out letterbox must also keep transparent bands in confirm.
        let rect = DynamicImage::ImageRgba8(ImageBuffer::from_pixel(600, 400, Rgba([10, 10, 10, 255])));
        let conf_rect = build_crop_preview(&rect, 0.5, (45.0, 90.0), 512, FilterType::Lanczos3);
        assert_eq!(conf_rect.get_pixel(256, 20)[3], 0, "confirm top band");
        assert_eq!(conf_rect.get_pixel(256, 490)[3], 0, "confirm bottom band");
        assert_eq!(conf_rect.get_pixel(256, 256)[3], 255, "confirm centre");
    }

    #[test]
    fn echo_matching_catches_near_duplicates() {
        assert!(crate::is_echo(
            "implementation part they wont ask you",
            "the implementation part they wont ask you"
        ));
        assert!(crate::is_echo("its like", "lake"));
        assert!(!crate::is_echo("lets start the sync", "sounds good to me"));
        assert!(!crate::is_echo("hello everyone", "yeah exactly"));
    }

    #[test]
    fn shortcut_parsing_canonicalizes_and_validates() {
        assert_eq!(crate::parse_shortcut("super+m").as_deref(), Some("super+m"));
        assert_eq!(crate::parse_shortcut(" Super+M ").as_deref(), Some("super+m"));
        assert_eq!(
            crate::parse_shortcut("shift+control+k").as_deref(),
            Some("ctrl+shift+k")
        );
        assert_eq!(
            crate::parse_shortcut("alt+super+space").as_deref(),
            Some("alt+super+space")
        );
        // No modifier, empty, non-printable key, unknown modifier.
        assert_eq!(crate::parse_shortcut("m"), None);
        assert_eq!(crate::parse_shortcut(""), None);
        assert_eq!(crate::parse_shortcut("super+escape"), None);
        assert_eq!(crate::parse_shortcut("hyper+m"), None);
        assert_eq!(crate::shortcut_label("super+m"), "Super+M");
        assert_eq!(crate::shortcut_label("ctrl+shift+k"), "Ctrl+Shift+K");
        assert_eq!(crate::shortcut_to_gnome_binding("super+m"), "<Super>m");
        assert_eq!(
            crate::shortcut_to_gnome_binding("ctrl+alt+k"),
            "<Ctrl><Alt>k"
        );
        assert_eq!(
            crate::shortcut_to_gnome_binding("super+comma"),
            "<Super>comma"
        );
    }

    #[test]
    fn intent_args_parse_each_flag() {
        let argv = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(
            crate::parse_intent_args(&argv(&["opendialogue"])),
            crate::IntentArgs::default()
        );
        assert!(crate::parse_intent_args(&argv(&["x", "--toggle-meeting"])).toggle_meeting);
        assert!(crate::parse_intent_args(&argv(&["x", "--autostart-meeting"])).autostart_meeting);
        let both = crate::parse_intent_args(&argv(&["x", "--toggle-meeting", "--autostart-meeting"]));
        assert!(both.toggle_meeting && both.autostart_meeting);
        // Near-miss spellings do not count.
        assert_eq!(
            crate::parse_intent_args(&argv(&["x", "--toggle-meetin", "--toggle"])),
            crate::IntentArgs::default()
        );
    }

    #[test]
    fn norm_text_matches_echo_variants() {
        assert_eq!(crate::norm_text("Hello, hello."), "hello hello");
        assert_eq!(crate::norm_text("Hello, hello."), crate::norm_text("hello hello"));
        assert_ne!(crate::norm_text("Hello there."), crate::norm_text("Hello everyone."));
    }

    /// Benchmark guard: pure silence and low noise must never become words
    /// ("Thank you" / "Bye" hallucinations), through VAD and through the
    /// engine directly.
    #[test]
    fn echo_matches_garbled_crosstalk_copies() {
        // Real pairs from meeting 35: clean system line vs garbled
        // microphone crosstalk of the same playback.
        let clean = "and so my fellow americans ask not what your country can do for you";
        let garbled = "and so my fellow americans what your country can do for you";
        assert!(crate::is_echo(garbled, clean));
        assert!(crate::is_echo(clean, garbled));
        let clean2 = "ask what you can do for your country";
        let garbled2 = "what you can do for your country";
        assert!(crate::is_echo(garbled2, clean2));
        // Meeting 33 pair: heavy garbling, short copy vs long clean line.
        assert!(crate::is_echo(
            "oh my fellow america and your country",
            clean
        ));
        // Unrelated lines must not match.
        assert!(!crate::is_echo(
            "send the report to nina tomorrow",
            "the meeting moved to three thirty"
        ));
    }

    #[test]
    fn echo_interval_matching_handles_merged_segments() {
        // Meeting 36: system merged both sentences into one segment
        // starting 8 s before the microphone fragment of sentence 2.
        assert!(crate::intervals_near(11.84, 14.64, 3.89, 14.37, 2.0));
        assert!(crate::intervals_near(3.89, 14.37, 11.84, 14.64, 2.0));
        // Clearly separate lines in time do not match.
        assert!(!crate::intervals_near(30.0, 32.0, 3.89, 14.37, 2.0));
    }

    #[test]
    #[serial_test::serial]
    fn silence_and_noise_produce_no_transcript() {
        let model = transcribe::model_path();
        if !model.exists() {
            eprintln!("skipping: model not downloaded");
            return;
        }
        let engine = transcribe::Engine::load(&model).expect("load engine");
        let silence = vec![0.0f32; 16_000 * 3];
        let segs = engine.transcribe(&silence).expect("transcribe silence");
        assert!(segs.is_empty(), "silence hallucinated: {segs:?}");
        let noise: Vec<f32> = (0..16_000 * 3)
            .map(|i| {
                let x = (i as u32).wrapping_mul(2_654_435_761);
                ((x >> 16) as f32 / 32_768.0 - 1.0) * 0.004
            })
            .collect();
        let segs = engine.transcribe(&noise).expect("transcribe noise");
        assert!(segs.is_empty(), "noise hallucinated: {segs:?}");
    }

    #[test]
    #[serial_test::serial]
    fn live_pipeline_transcribes_sample() {
        let model = transcribe::model_path();
        let sample = store::data_dir().join("test-data/jfk.wav");
        if !model.exists() || !sample.exists() {
            eprintln!("skipping: model or sample not downloaded");
            return;
        }
        let samples = transcribe::read_wav_16k_mono(&sample).expect("read sample");
        let mut vad = Vad::new("You");
        let mut utterances = Vec::new();
        for frame in samples.chunks(480) {
            if let Some(u) = vad.push_frame(frame) {
                utterances.push(u);
            }
        }
        if let Some(u) = vad.finish() {
            utterances.push(u);
        }
        assert!(!utterances.is_empty(), "VAD found no speech");
        let engine = transcribe::Engine::load(&model).expect("load engine");
        let mut text = String::new();
        for u in &utterances {
            for seg in engine.transcribe(&u.samples).expect("transcribe utterance") {
                text.push_str(&seg.text);
                text.push(' ');
            }
        }
        eprintln!("utterances: {}, text: {}", utterances.len(), text);
        assert!(
            text.to_lowercase().contains("ask not"),
            "pipeline text missing expected words: {text}"
        );
    }
}
