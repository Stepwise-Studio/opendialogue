//! Silent background watcher: detects a likely in-progress meeting from
//! PipeWire audio streams, then asks the user (notification) whether to
//! start transcribing. It never records anything by itself.
//!
//! Detection rule (v2): the same application must hold both a
//! microphone capture stream and a playback stream at once, and the
//! pair must clear one of two evidence tiers (see `meeting_tier`):
//! - Strong: a known meeting app (Zoom, Teams, Slack, Webex, Discord,
//!   Jitsi, ... by name or `application.process.binary`), or any app
//!   whose streams carry a communication signal (`media.role` /
//!   `media.category` mentioning VoIP, Phone, Telephony,
//!   Communication, Conferencing or RTC). Needs 2 polls (~4 s).
//! - Weak: any other (non-browser) app. Needs 15 polls (~30 s) of
//!   uninterrupted capture+playback, so short dictation bursts and
//!   media-plus-mic coincidences do not prompt.
//! Browsers count only on the strong tier: a browser tab playing
//! audio while the user dictates into a page otherwise matches the
//! old both-streams signature exactly, which caused false prompts.
//! Known limitation: a browser meeting that exposes no role/category
//! signal (some WebRTC stacks leave both unset) will not prompt; the
//! user can still start recording manually or via the shortcut.
//! Known dictation/transcription tools never count. Our own capture
//! tools are excluded as before.
//!
//! Auto-detect gate: the app's Settings toggle is mirrored to
//! `auto-detect.txt` in this data dir (`on`/`off`, missing = on; the
//! SQLite `auto_detect_meetings` setting is the app-side source of
//! truth). When off, the watcher exits at startup or within one poll
//! so desktop login autostart simply no-ops. The watcher only reads
//! the file; it never writes it, so it cannot override a manual change.

use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const EXCLUDED_APPS: &[&str] = &[
    "pw-cat",
    "pw-record",
    "wpctl",
    "pw-top",
    "pipewire",
    "wireplumber",
    "opendialogue",
    "opendialogue-watcher",
    "neverland-meetings",
    "neverland-watcher",
];

const POLL_SECS: u64 = 2;
/// Consecutive strong-tier polls before prompting (~4 s).
const NEEDED_STREAK: u32 = 2;
/// Consecutive polls (strong or weak) before prompting on the weak
/// tier alone: 15 x 2 s = ~30 s of sustained capture+playback.
const WEAK_NEEDED_STREAK: u32 = 15;
/// Settings mirror file written by the app (see module docs).
const AUTO_DETECT_FILE: &str = "auto-detect.txt";

fn data_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let base = std::env::var("LOCALAPPDATA")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| std::env::var("APPDATA").ok().filter(|s| !s.is_empty()))
            .or_else(|| std::env::var("USERPROFILE").ok().filter(|s| !s.is_empty()))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        return base.join("OpenDialogue");
    }
    #[cfg(not(target_os = "windows"))]
    {
        let base = match std::env::var("XDG_DATA_HOME") {
            Ok(xdg) if !xdg.is_empty() => PathBuf::from(xdg),
            _ => {
                let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
                PathBuf::from(home).join(".local/share")
            }
        };
        let modern = base.join("opendialogue");
        let legacy = base.join("neverland-meetings");
        if !modern.exists() && legacy.exists() {
            let _ = std::fs::rename(&legacy, &modern);
        }
        modern
    }
}

/// How an app is classified for the detection tiers. Matching is by
/// lower-case substring over the application/node name and the
/// process binary (`application.process.binary`), which is what
/// PipeWire reports for real streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppKind {
    /// Known meeting/calling app: Zoom, Teams, Slack, Webex, Discord...
    Meeting,
    /// Web browser: only counts with a communication signal (below).
    Browser,
    /// Known dictation/transcription tool: never counts.
    Dictation,
    /// Anything else: counts only after a long sustained streak.
    Generic,
}

const MEETING_APP_MARKERS: &[&str] = &[
    "zoom", "webex", "jitsi", "gotomeeting", "gotowebinar", "bluejeans", "whereby",
];
/// Substrings matched against name+binary. "teams" and "slack" are
/// also matched as whole words by the caller via separator checks;
/// plain substring is fine here because no common non-meeting app
/// name contains them.
const MEETING_SUBSTRINGS: &[&str] = &["zoom", "webex", "slack", "discord", "jitsi", "teams"];
const BROWSER_MARKERS: &[&str] = &[
    "chrome", "chromium", "firefox", "brave", "vivaldi", "opera", "edge", "zen-browser",
    "librewolf", "waterfox",
];
const DICTATION_MARKERS: &[&str] = &[
    "voxtype", "nerd-dictation", "nerd_dictation", "handy", "dictation", "whisper",
    "vosk", "speech-note", "speechnote", "voice-typing", "voicetype",
];
/// `media.role` / `media.category` substrings that mark a stream as
/// a call rather than media playback or local capture.
const COMMS_MARKERS: &[&str] = &[
    "voip", "phone", "telephony", "communication", "conferenc", "rtc",
];

fn classify_app(name: &str, binary: Option<&str>) -> AppKind {
    let mut hay = name.to_lowercase();
    if let Some(b) = binary {
        // pw-dump reports a bare binary name, but tolerate paths.
        let base = b.rsplit('/').next().unwrap_or(b);
        hay.push(' ');
        hay.push_str(&base.to_lowercase());
    }
    if DICTATION_MARKERS.iter().any(|m| hay.contains(m)) {
        return AppKind::Dictation;
    }
    if MEETING_APP_MARKERS.iter().any(|m| hay.contains(m))
        || MEETING_SUBSTRINGS.iter().any(|m| hay.contains(m))
    {
        return AppKind::Meeting;
    }
    if BROWSER_MARKERS.iter().any(|m| hay.contains(m)) {
        return AppKind::Browser;
    }
    AppKind::Generic
}

/// True when either stream of this app carries a communication
/// role/category signal.
fn has_comms_signal(props: &Value) -> bool {
    ["media.role", "media.category"].iter().any(|key| {
        prop_str(props, key).is_some_and(|v| {
            let v = v.to_lowercase();
            COMMS_MARKERS.iter().any(|m| v.contains(m))
        })
    })
}

#[derive(Debug, Default)]
struct AppStreams {
    has_in: bool,
    has_out: bool,
    comms_signal: bool,
    kind: AppKind,
}

impl Default for AppKind {
    fn default() -> Self {
        AppKind::Generic
    }
}

#[derive(Default)]
struct Streams {
    apps: HashMap<String, AppStreams>,
}

fn prop_str(props: &Value, key: &str) -> Option<String> {
    match props.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

/// App key for a stream node: application name, falling back to node name.
fn app_key(props: &Value) -> Option<String> {
    let key = prop_str(props, "application.name")
        .or_else(|| prop_str(props, "node.name"))?
        .to_lowercase();
    if EXCLUDED_APPS.contains(&key.as_str()) || key.starts_with("pw-") {
        return None;
    }
    Some(key)
}

fn parse_streams(dump: &Value) -> Streams {
    let mut out = Streams::default();
    let Some(nodes) = dump.as_array() else {
        return out;
    };
    for node in nodes {
        if node.get("type").and_then(Value::as_str) != Some("PipeWire:Interface:Node") {
            continue;
        }
        let Some(props) = node.pointer("/info/props") else {
            continue;
        };
        let Some(class) = prop_str(props, "media.class") else {
            continue;
        };
        let Some(key) = app_key(props) else {
            continue;
        };
        let is_in = class == "Stream/Input/Audio";
        let is_out = class == "Stream/Output/Audio";
        if !is_in && !is_out {
            continue;
        }
        let binary = prop_str(props, "application.process.binary");
        let entry = out.apps.entry(key.clone()).or_default();
        // Classification is per app; first stream wins (name/binary
        // are properties of the app, shared across its streams).
        if entry.kind == AppKind::Generic {
            entry.kind = classify_app(&key, binary.as_deref());
        }
        if is_in {
            entry.has_in = true;
        } else {
            entry.has_out = true;
        }
        if has_comms_signal(props) {
            entry.comms_signal = true;
        }
    }
    out
}

/// Evidence tier for one poll. Strong prompts after 2 polls, Weak
/// (generic apps only) after 15 sustained polls; browsers and
/// dictation tools never reach Weak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier {
    None,
    Weak,
    Strong,
}

fn meeting_tier(s: &Streams) -> Tier {
    let mut tier = Tier::None;
    for app in s.apps.values() {
        if !(app.has_in && app.has_out) {
            continue;
        }
        match app.kind {
            AppKind::Dictation => {}
            AppKind::Meeting => return Tier::Strong,
            AppKind::Browser => {
                if app.comms_signal {
                    return Tier::Strong;
                }
            }
            AppKind::Generic => {
                tier = if app.comms_signal {
                    return Tier::Strong;
                } else {
                    Tier::Weak
                };
            }
        }
    }
    tier
}

/// True when any single app clears either tier this poll (kept for
/// tests/debug; the poll loop uses the tier streaks).
#[allow(dead_code)]
fn meeting_present(s: &Streams) -> bool {
    meeting_tier(s) != Tier::None
}

/// Parse the auto-detect mirror file. Accepts on/off spellings the
/// app writes (`on`/`off`) plus 1/0 and true/false; anything else is
/// treated as unset by the caller.
fn parse_auto_detect(raw: &str) -> Option<bool> {
    match raw.trim().to_lowercase().as_str() {
        "on" | "1" | "true" | "yes" => Some(true),
        "off" | "0" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Settings gate: missing/unparseable mirror file means ON (the
/// pre-toggle default). The watcher only reads this file.
fn auto_detect_enabled(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(AUTO_DETECT_FILE))
        .ok()
        .and_then(|t| parse_auto_detect(&t))
        .unwrap_or(true)
}

#[cfg(not(target_os = "windows"))]
fn dump_now() -> Option<Value> {
    let out = Command::new("pw-dump").output().ok()?;
    serde_json::from_slice(&out.stdout).ok()
}

#[cfg(target_os = "windows")]
fn dump_now() -> Option<Value> {
    None
}

/// The app binary next to this watcher (modern name, then legacy).
fn sibling_app() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let modern_name = if cfg!(target_os = "windows") {
        "opendialogue.exe"
    } else {
        "opendialogue"
    };
    let modern = dir.join(modern_name);
    if modern.exists() {
        Some(modern)
    } else {
        let legacy = dir.join("neverland-meetings");
        legacy.exists().then_some(legacy)
    }
}

/// Ask via desktop notification. Returns true when the user pressed the
/// Start action, which launches the app already recording.
fn ask_and_launch() -> bool {
    #[cfg(target_os = "windows")]
    {
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Add-Type -AssemblyName PresentationFramework; \
                 $res = [System.Windows.MessageBox]::Show(\
                 'A meeting seems to be in progress. Start transcribing with OpenDialogue?', \
                 'OpenDialogue - Meeting detected', \
                 [System.Windows.MessageBoxButton]::YesNo, \
                 [System.Windows.MessageBoxImage]::Information); \
                 if ($res -eq 'Yes') { Write-Output 'start' }",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output();
        let Ok(out) = out else {
            return false;
        };
        if String::from_utf8_lossy(&out.stdout).trim() != "start" {
            return false;
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let Ok(out) = Command::new("notify-send")
            .args([
                "--app-name=OpenDialogue",
                "--wait",
                "--expire-time=60000",
                "--action=start=Start transcribing",
                "Meeting detected",
                "A meeting seems to be in progress.",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
        else {
            return false;
        };
        if String::from_utf8_lossy(&out.stdout).trim() != "start" {
            return false;
        }
    }
    let Some(app) = sibling_app() else {
        eprintln!("watcher: sibling opendialogue binary not found");
        return false;
    };
    match Command::new(app)
        .arg("--autostart-meeting")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(_) => true,
        Err(e) => {
            eprintln!("watcher: could not launch app: {e}");
            false
        }
    }
}

fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "windows")]
    {
        let Ok(out) = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
        else {
            return false;
        };
        String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
    }
    #[cfg(not(target_os = "windows"))]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
}

/// One watcher only: a pid file whose process still exists blocks a second.
fn already_running(dir: &Path) -> bool {
    let pidfile = dir.join("watcher.pid");
    if let Ok(text) = std::fs::read_to_string(&pidfile) {
        if let Ok(pid) = text.trim().parse::<u32>() {
            if pid_alive(pid) {
                return true;
            }
        }
    }
    let _ = std::fs::write(&pidfile, std::process::id().to_string());
    false
}

/// True while our own app is already recording (capsule state file).
fn app_recording() -> bool {
    let path = data_dir().join("capsule-state.json");
    let Ok(bytes) = std::fs::read(path) else {
        return false;
    };
    serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v.get("recording").and_then(Value::as_bool))
        .unwrap_or(false)
}

// ===== Meeting-toggle shortcut sync =====
// The app's Settings page stores the toggle combo in
// `shortcut.txt` (canonical form, e.g. `super+m`; missing/invalid
// falls back to `super+m`) and applies it to GNOME immediately.
// This watcher re-applies it on every poll when the file's combo
// changes, so hand-edits to the file are honored too — via GNOME
// custom keybindings, which need no shell restart. (The capsule
// extension has no keybinding schema/settings, so it cannot
// register accelerators itself; that is why this lives here.)
// The parse/apply logic mirrors `src/main.rs`.

const DEFAULT_SHORTCUT: &str = "super+m";
const SHORTCUT_NAMED_KEYS: &[&str] = &[
    "space", "minus", "equal", "comma", "period", "slash", "backslash", "semicolon",
    "apostrophe", "bracketleft", "bracketright", "grave",
];

fn parse_shortcut(raw: &str) -> Option<String> {
    let text = raw.trim().to_lowercase();
    if text.is_empty() {
        return None;
    }
    let parts: Vec<&str> = text.split('+').collect();
    if parts.len() < 2 {
        return None;
    }
    let key = parts[parts.len() - 1];
    let key_ok = (key.chars().count() == 1
        && !key.chars().next().unwrap().is_whitespace()
        && key != "+")
        || SHORTCUT_NAMED_KEYS.contains(&key);
    if !key_ok {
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
    let mut out: Vec<&str> = names
        .iter()
        .copied()
        .zip(seen)
        .filter(|(_, on)| *on)
        .map(|(n, _)| n)
        .collect();
    if out.is_empty() {
        return None;
    }
    out.push(key);
    Some(out.join("+"))
}

fn load_shortcut(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("shortcut.txt"))
        .ok()
        .and_then(|t| parse_shortcut(&t))
        .unwrap_or_else(|| DEFAULT_SHORTCUT.to_string())
}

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

#[cfg(not(target_os = "windows"))]
fn gsettings_get(schema: &str, key: &str) -> Option<String> {
    let out = Command::new("gsettings")
        .args(["get", schema, key])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(not(target_os = "windows"))]
fn gsettings_set(schema: &str, key: &str, value: &str) -> bool {
    Command::new("gsettings")
        .args(["set", schema, key, value])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

#[cfg(not(target_os = "windows"))]
fn gsettings_unquote(raw: &str) -> String {
    raw.trim().trim_matches('\'').to_string()
}

/// Point GNOME's OpenDialogue custom keybinding at `shortcut`,
/// reusing the existing entry (matched by command, name, or an
/// already-equal binding) or creating `opendialogue-toggle/`.
fn apply_shortcut_gsettings(shortcut: &str) -> bool {
    #[cfg(target_os = "windows")]
    {
        let _ = shortcut;
        return true;
    }
    #[cfg(not(target_os = "windows"))]
    {
    let Some(app) = sibling_app() else {
        eprintln!("watcher: sibling opendialogue binary not found");
        return false;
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

fn main() {
    let dir = data_dir();
    let _ = std::fs::create_dir_all(&dir);
    // Settings gate (checked again every poll): OFF means do not run
    // at all, including when login autostart launches us.
    if !auto_detect_enabled(&dir) {
        eprintln!("[watcher] auto-detect off, exiting");
        return;
    }
    if already_running(&dir) {
        return;
    }
    // Smoke-test hook: OPENDIALOGUE_WATCHER_FORCE=1 pretends a meeting is live.
    let forced =
        std::env::var_os("OPENDIALOGUE_WATCHER_FORCE").is_some() || std::env::var_os("NEVERLAND_WATCHER_FORCE").is_some();
    let debug =
        std::env::var_os("OPENDIALOGUE_WATCHER_DEBUG").is_some() || std::env::var_os("NEVERLAND_WATCHER_DEBUG").is_some();
    let mut strong_streak: u32 = 0;
    let mut weak_streak: u32 = 0;
    let mut last_notify: Option<std::time::Instant> = None;
    let mut was_recording = false;
    let mut applied_shortcut: Option<String> = None;
    loop {
        std::thread::sleep(Duration::from_secs(POLL_SECS));
        // Re-check the Settings gate every poll: turning auto-detect
        // off must stop this process within one poll cycle, even
        // though login autostart may have launched it earlier.
        if !auto_detect_enabled(&dir) {
            eprintln!("[watcher] auto-detect off, exiting");
            break;
        }
        // Keep GNOME's toggle binding in sync with shortcut.txt
        // (applied once at startup via the None sentinel, then on
        // every change). Failures retry next poll.
        let want = load_shortcut(&dir);
        if applied_shortcut.as_deref() != Some(want.as_str()) {
            if apply_shortcut_gsettings(&want) {
                eprintln!("[watcher] shortcut applied: {want}");
                applied_shortcut = Some(want);
            } else {
                eprintln!("[watcher] shortcut apply failed for {want}, will retry");
            }
        }
        let streams = if forced {
            Streams::default()
        } else {
            let Some(dump) = dump_now() else {
                continue;
            };
            parse_streams(&dump)
        };
        let tier = if forced {
            Tier::Strong
        } else {
            meeting_tier(&streams)
        };
        let recording_now = app_recording();
        if debug {
            eprintln!(
                "[watcher] tier={tier:?} recording={recording_now} strong_streak={strong_streak} weak_streak={weak_streak} apps={:?}",
                streams.apps.keys().collect::<Vec<_>>()
            );
        }
        if recording_now {
            // Already transcribing: stay quiet and reset all timers.
            strong_streak = 0;
            weak_streak = 0;
            last_notify = None;
        } else if was_recording {
            // Just stopped on purpose: do not nag again for 5 minutes.
            last_notify = Some(std::time::Instant::now());
        }
        was_recording = recording_now;
        if recording_now {
            continue;
        }
        if tier == Tier::None {
            strong_streak = 0;
            weak_streak = 0;
            last_notify = None;
            continue;
        }
        // After a dismissed notification, stay quiet for 5 minutes even
        // while the pattern persists. Pattern loss re-arms instantly.
        if last_notify
            .map(|t| t.elapsed() < Duration::from_secs(300))
            .unwrap_or(false)
        {
            continue;
        }
        strong_streak = if tier == Tier::Strong {
            strong_streak + 1
        } else {
            0
        };
        weak_streak += 1;
        if strong_streak >= NEEDED_STREAK || weak_streak >= WEAK_NEEDED_STREAK {
            let acted = ask_and_launch();
            eprintln!("[watcher] notified, user acted={acted}");
            last_notify = Some(std::time::Instant::now());
            strong_streak = 0;
            weak_streak = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn node(class: &str, app: &str) -> Value {
        json!({
            "type": "PipeWire:Interface:Node",
            "info": { "props": { "media.class": class, "application.name": app } }
        })
    }

    fn node_full(
        class: &str,
        app: &str,
        binary: Option<&str>,
        role: Option<&str>,
        category: Option<&str>,
    ) -> Value {
        let mut props = serde_json::Map::new();
        props.insert("media.class".into(), Value::String(class.into()));
        props.insert("application.name".into(), Value::String(app.into()));
        if let Some(b) = binary {
            props.insert(
                "application.process.binary".into(),
                Value::String(b.into()),
            );
        }
        if let Some(r) = role {
            props.insert("media.role".into(), Value::String(r.into()));
        }
        if let Some(c) = category {
            props.insert("media.category".into(), Value::String(c.into()));
        }
        json!({
            "type": "PipeWire:Interface:Node",
            "info": { "props": props }
        })
    }

    #[test]
    fn mic_and_playback_same_app_is_a_meeting() {
        // Classic meeting app: strong tier on streams alone.
        let dump = json!([
            node("Stream/Input/Audio", "Zoom"),
            node("Stream/Output/Audio", "Zoom"),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::Strong);
        assert!(meeting_present(&parse_streams(&dump)));
    }

    #[test]
    fn browser_voice_without_signal_is_not_a_meeting() {
        // The reported false positive: browser plays audio while the
        // user dictates into a page. Both streams, no comms signal.
        let dump = json!([
            node_full(
                "Stream/Input/Audio",
                "Google Chrome",
                Some("chrome"),
                None,
                None
            ),
            node_full(
                "Stream/Output/Audio",
                "Google Chrome",
                Some("chrome"),
                Some("Music"),
                None
            ),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::None);
        assert!(!meeting_present(&parse_streams(&dump)));
    }

    #[test]
    fn browser_meeting_with_voip_signal_is_strong() {
        // Google Meet-shaped: browser streams carrying a VoIP role.
        let dump = json!([
            node_full(
                "Stream/Input/Audio",
                "Firefox",
                Some("firefox"),
                Some("VoIP"),
                None
            ),
            node_full(
                "Stream/Output/Audio",
                "Firefox",
                Some("firefox"),
                None,
                Some("Communication")
            ),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::Strong);
    }

    #[test]
    fn dictation_tools_never_count() {
        let dump = json!([
            node_full(
                "Stream/Input/Audio",
                "Handy",
                Some("handy"),
                None,
                None
            ),
            node_full(
                "Stream/Output/Audio",
                "Handy",
                Some("handy"),
                Some("VoIP"),
                None
            ),
            node_full(
                "Stream/Input/Audio",
                "Voxtype",
                Some("voxtype"),
                None,
                None
            ),
            node_full(
                "Stream/Output/Audio",
                "Voxtype",
                Some("voxtype"),
                None,
                None
            ),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::None);
    }

    #[test]
    fn generic_app_is_weak_not_strong() {
        // Unknown app with both streams but no signal: only the
        // sustained weak tier can prompt (30 s), never instantly.
        let dump = json!([
            node("Stream/Input/Audio", "SomeNewCallApp"),
            node("Stream/Output/Audio", "SomeNewCallApp"),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::Weak);
    }

    #[test]
    fn teams_by_binary_is_strong_even_with_other_name() {
        let dump = json!([
            node_full(
                "Stream/Input/Audio",
                "Electron",
                Some("ms-teams"),
                None,
                None
            ),
            node_full(
                "Stream/Output/Audio",
                "Electron",
                Some("ms-teams"),
                None,
                None
            ),
        ]);
        assert_eq!(meeting_tier(&parse_streams(&dump)), Tier::Strong);
    }

    #[test]
    fn auto_detect_gate_parsing_defaults_on() {
        assert_eq!(parse_auto_detect("on"), Some(true));
        assert_eq!(parse_auto_detect("off"), Some(false));
        assert_eq!(parse_auto_detect(" OFF\n"), Some(false));
        assert_eq!(parse_auto_detect("1"), Some(true));
        assert_eq!(parse_auto_detect("0"), Some(false));
        assert_eq!(parse_auto_detect("junk"), None);
        assert_eq!(parse_auto_detect(""), None);
        let dir = std::env::temp_dir().join("opendialogue-watcher-test-gate");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Missing file defaults ON (pre-toggle behavior).
        assert!(auto_detect_enabled(&dir));
        std::fs::write(dir.join(AUTO_DETECT_FILE), "off\n").unwrap();
        assert!(!auto_detect_enabled(&dir));
        std::fs::write(dir.join(AUTO_DETECT_FILE), "on\n").unwrap();
        assert!(auto_detect_enabled(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn playback_alone_is_not_a_meeting() {
        let dump = json!([node("Stream/Output/Audio", "Firefox")]);
        assert!(!meeting_present(&parse_streams(&dump)));
    }

    #[test]
    fn different_apps_do_not_count() {
        let dump = json!([
            node("Stream/Input/Audio", "Zoom"),
            node("Stream/Output/Audio", "Spotify"),
        ]);
        assert!(!meeting_present(&parse_streams(&dump)));
    }

    #[test]
    fn shortcut_file_parsing_falls_back_to_super_m() {
        assert_eq!(parse_shortcut("super+m").as_deref(), Some("super+m"));
        assert_eq!(
            parse_shortcut("Ctrl+Shift+K").as_deref(),
            Some("ctrl+shift+k")
        );
        assert_eq!(parse_shortcut("m"), None);
        assert_eq!(parse_shortcut("garbage"), None);
        assert_eq!(shortcut_to_gnome_binding("super+m"), "<Super>m");
        assert_eq!(
            shortcut_to_gnome_binding("ctrl+alt+t"),
            "<Ctrl><Alt>t"
        );
        let dir = std::env::temp_dir().join("opendialogue-watcher-test-shortcut");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Missing file falls back to the default.
        assert_eq!(load_shortcut(&dir), "super+m");
        std::fs::write(dir.join("shortcut.txt"), "alt+9\n").unwrap();
        assert_eq!(load_shortcut(&dir), "alt+9");
        std::fs::write(dir.join("shortcut.txt"), "nonsense").unwrap();
        assert_eq!(load_shortcut(&dir), "super+m");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn own_capture_tools_are_ignored() {
        let dump = json!([
            node("Stream/Input/Audio", "pw-cat"),
            node("Stream/Output/Audio", "pw-cat"),
            node("Stream/Input/Audio", "Google Chrome"),
        ]);
        assert!(!meeting_present(&parse_streams(&dump)));
    }
}
