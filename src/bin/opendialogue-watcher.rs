//! Silent background watcher: detects a likely in-progress meeting from
//! PipeWire audio streams, then asks the user (notification) whether to
//! start transcribing. It never records anything by itself.
//!
//! Detection rule (v1): the same application holds both a microphone
//! capture stream and a playback stream at once, seen on two polls in a
//! row. Our own capture tools are excluded.

use serde_json::Value;
use std::collections::HashSet;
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
const NEEDED_STREAK: u32 = 2;

fn data_dir() -> PathBuf {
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

#[derive(Default)]
struct Streams {
    inputs: HashSet<String>,
    outputs: HashSet<String>,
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
        if class == "Stream/Input/Audio" {
            out.inputs.insert(key);
        } else if class == "Stream/Output/Audio" {
            out.outputs.insert(key);
        }
    }
    out
}

fn meeting_present(s: &Streams) -> bool {
    s.inputs.intersection(&s.outputs).next().is_some()
}

fn dump_now() -> Option<Value> {
    let out = Command::new("pw-dump").output().ok()?;
    serde_json::from_slice(&out.stdout).ok()
}

/// The app binary next to this watcher (modern name, then legacy).
fn sibling_app() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let modern = dir.join("opendialogue");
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

/// One watcher only: a pid file whose process still exists blocks a second.
fn already_running(dir: &Path) -> bool {
    let pidfile = dir.join("watcher.pid");
    if let Ok(text) = std::fs::read_to_string(&pidfile) {
        if let Ok(pid) = text.trim().parse::<u32>() {
            if Path::new(&format!("/proc/{pid}")).exists() {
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

fn gsettings_set(schema: &str, key: &str, value: &str) -> bool {
    Command::new("gsettings")
        .args(["set", schema, key, value])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn gsettings_unquote(raw: &str) -> String {
    raw.trim().trim_matches('\'').to_string()
}

/// Point GNOME's OpenDialogue custom keybinding at `shortcut`,
/// reusing the existing entry (matched by command, name, or an
/// already-equal binding) or creating `opendialogue-toggle/`.
fn apply_shortcut_gsettings(shortcut: &str) -> bool {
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

fn main() {
    let dir = data_dir();
    let _ = std::fs::create_dir_all(&dir);
    if already_running(&dir) {
        return;
    }
    // Smoke-test hook: OPENDIALOGUE_WATCHER_FORCE=1 pretends a meeting is live.
    let forced =
        std::env::var_os("OPENDIALOGUE_WATCHER_FORCE").is_some() || std::env::var_os("NEVERLAND_WATCHER_FORCE").is_some();
    let debug =
        std::env::var_os("OPENDIALOGUE_WATCHER_DEBUG").is_some() || std::env::var_os("NEVERLAND_WATCHER_DEBUG").is_some();
    let mut streak: u32 = 0;
    let mut last_notify: Option<std::time::Instant> = None;
    let mut was_recording = false;
    let mut applied_shortcut: Option<String> = None;
    loop {
        std::thread::sleep(Duration::from_secs(POLL_SECS));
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
        let present = forced || meeting_present(&streams);
        let recording_now = app_recording();
        if debug {
            eprintln!(
                "[watcher] present={present} recording={recording_now} streak={streak} inputs={:?} outputs={:?}",
                streams.inputs, streams.outputs
            );
        }
        if recording_now {
            // Already transcribing: stay quiet and reset all timers.
            streak = 0;
            last_notify = None;
        } else if was_recording {
            // Just stopped on purpose: do not nag again for 5 minutes.
            last_notify = Some(std::time::Instant::now());
        }
        was_recording = recording_now;
        if recording_now {
            continue;
        }
        if !present {
            streak = 0;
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
        streak += 1;
        if streak >= NEEDED_STREAK {
            let acted = ask_and_launch();
            eprintln!("[watcher] notified, user acted={acted}");
            last_notify = Some(std::time::Instant::now());
            streak = 0;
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

    #[test]
    fn mic_and_playback_same_app_is_a_meeting() {
        let dump = json!([
            node("Stream/Input/Audio", "Google Chrome"),
            node("Stream/Output/Audio", "Google Chrome"),
        ]);
        assert!(meeting_present(&parse_streams(&dump)));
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
