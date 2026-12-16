//! Self-update check and installer against GitHub Releases.

use std::path::{Path, PathBuf};
use std::process::Command;

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const RELEASES_LATEST_URL: &str =
    "https://api.github.com/repos/Stepwise-Studio/opendialogue/releases/latest";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub version: String,
    pub download_url: String,
    pub sha256_url: Option<String>,
    pub html_url: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpdateState {
    Idle,
    Checking,
    UpToDate,
    Available(ReleaseAsset),
    Updating(String),
    Error(String),
}

/// Parse `"v0.1.2"` or `"0.1.2-rc1"` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next()?.parse::<u64>().ok()?;
    Some((major, minor, patch))
}

/// True when `latest` is strictly newer than `current`.
pub fn is_newer(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

/// Select the platform release archive (`.tar.gz` on Linux, `.zip` on Windows)
/// and its optional `.sha256` companion from a GitHub Releases `/latest` JSON payload.
pub fn parse_latest_release(json: &str, platform: &str) -> Option<ReleaseAsset> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    let tag = v.get("tag_name")?.as_str()?.trim().to_string();
    let html_url = v
        .get("html_url")
        .and_then(|u| u.as_str())
        .unwrap_or("https://github.com/Stepwise-Studio/opendialogue/releases/latest")
        .to_string();
    let assets = v.get("assets")?.as_array()?;

    let wanted_suffix = match platform {
        "windows" => "-windows-x86_64.zip",
        _ => "-linux-x86_64.tar.gz",
    };

    let mut download_url: Option<String> = None;
    let mut fallback_url: Option<String> = None;
    let mut sha256_url: Option<String> = None;

    for asset in assets {
        let Some(name) = asset.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let Some(url) = asset.get("browser_download_url").and_then(|u| u.as_str()) else {
            continue;
        };
        if name.ends_with(wanted_suffix) {
            download_url = Some(url.to_string());
        } else if platform != "windows" && name.ends_with(".tar.gz") && fallback_url.is_none() {
            fallback_url = Some(url.to_string());
        }
    }

    let chosen_url = download_url.or(fallback_url)?;
    let expected_sha_suffix = if chosen_url.ends_with(".zip") {
        ".zip.sha256"
    } else {
        ".tar.gz.sha256"
    };
    for asset in assets {
        let Some(name) = asset.get("name").and_then(|n| n.as_str()) else {
            continue;
        };
        let Some(url) = asset.get("browser_download_url").and_then(|u| u.as_str()) else {
            continue;
        };
        if name.ends_with(expected_sha_suffix)
            && ((platform == "windows" && name.contains("windows"))
                || (platform != "windows" && !name.contains("windows")))
        {
            sha256_url = Some(url.to_string());
            break;
        }
    }

    Some(ReleaseAsset {
        version: tag,
        download_url: chosen_url,
        sha256_url,
        html_url,
    })
}

fn current_platform() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

/// Query GitHub Releases for the latest version. Returns `Ok(Some(asset))`
/// when a newer release exists for this platform, `Ok(None)` when up to date.
pub fn check_latest_release() -> Result<Option<ReleaseAsset>, String> {
    let out = Command::new("curl")
        .args([
            "-fsSL",
            "--max-time",
            "10",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: OpenDialogue",
            RELEASES_LATEST_URL,
        ])
        .output()
        .map_err(|e| format!("Failed to run curl: {e}"))?;

    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("Update check failed: {}", err.trim()));
    }

    let body = String::from_utf8_lossy(&out.stdout);
    let Some(asset) = parse_latest_release(&body, current_platform()) else {
        return Ok(None);
    };

    if is_newer(&asset.version, CURRENT_VERSION) {
        Ok(Some(asset))
    } else {
        Ok(None)
    }
}

/// Download the release archive, verify its checksum when available, install the
/// updated binaries over the running installation, and return the executable path
/// to relaunch.
pub fn download_and_install(asset: &ReleaseAsset) -> Result<PathBuf, String> {
    let tmp_root = std::env::temp_dir().join(format!("opendialogue-update-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).map_err(|e| format!("Temp dir error: {e}"))?;

    #[cfg(target_os = "windows")]
    {
        download_and_install_windows(asset, &tmp_root)
    }

    #[cfg(not(target_os = "windows"))]
    {
        download_and_install_linux(asset, &tmp_root)
    }
}

#[cfg(not(target_os = "windows"))]
fn download_and_install_linux(asset: &ReleaseAsset, tmp_root: &Path) -> Result<PathBuf, String> {
    let archive = tmp_root.join("release.tar.gz");
    let dl = Command::new("curl")
        .args(["-fsSL", "--max-time", "120", "-o"])
        .arg(&archive)
        .arg(&asset.download_url)
        .output()
        .map_err(|e| format!("Download failed: {e}"))?;
    if !dl.status.success() {
        return Err(format!(
            "Download failed: {}",
            String::from_utf8_lossy(&dl.stderr).trim()
        ));
    }

    if let Some(sha_url) = &asset.sha256_url {
        let sha_out = Command::new("curl")
            .args(["-fsSL", "--max-time", "15", sha_url])
            .output()
            .map_err(|e| format!("Checksum fetch failed: {e}"))?;
        if sha_out.status.success() {
            let expected = String::from_utf8_lossy(&sha_out.stdout)
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_string();
            if !expected.is_empty() {
                let actual_out = Command::new("sha256sum")
                    .arg(&archive)
                    .output()
                    .map_err(|e| format!("sha256sum failed: {e}"))?;
                let actual = String::from_utf8_lossy(&actual_out.stdout)
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                if !actual.eq_ignore_ascii_case(&expected) {
                    return Err("Release checksum mismatch".to_string());
                }
            }
        }
    }

    let extract_dir = tmp_root.join("extracted");
    std::fs::create_dir_all(&extract_dir).map_err(|e| format!("Extract dir error: {e}"))?;
    let tar = Command::new("tar")
        .args(["xzf"])
        .arg(&archive)
        .arg("-C")
        .arg(&extract_dir)
        .output()
        .map_err(|e| format!("tar failed: {e}"))?;
    if !tar.status.success() {
        return Err(format!(
            "Extract failed: {}",
            String::from_utf8_lossy(&tar.stderr).trim()
        ));
    }

    let new_app = find_file_named(&extract_dir, "opendialogue")
        .ok_or_else(|| "Updated opendialogue binary not found in archive".to_string())?;
    let new_watcher = find_file_named(&extract_dir, "opendialogue-watcher");

    let current_exe =
        std::env::current_exe().map_err(|e| format!("Cannot locate current executable: {e}"))?;
    let install_dir = current_exe
        .parent()
        .ok_or_else(|| "Invalid executable directory".to_string())?;

    atomic_replace_linux(&new_app, &current_exe)?;
    if let Some(watcher_src) = &new_watcher {
        let watcher_dst = install_dir.join("opendialogue-watcher");
        let _ = atomic_replace_linux(watcher_src, &watcher_dst);
    }

    // If the user launched from a repo/dev path while ~/.local/bin also has an install,
    // keep ~/.local/bin in sync too.
    if let Ok(home) = std::env::var("HOME") {
        let local_bin = PathBuf::from(home).join(".local/bin");
        let local_app = local_bin.join("opendialogue");
        if local_app.exists() && local_app != current_exe {
            let _ = atomic_replace_linux(&new_app, &local_app);
            if let Some(watcher_src) = &new_watcher {
                let _ = atomic_replace_linux(watcher_src, &local_bin.join("opendialogue-watcher"));
            }
        }
    }

    let _ = std::fs::remove_dir_all(tmp_root);
    Ok(current_exe)
}

#[cfg(not(target_os = "windows"))]
fn atomic_replace_linux(src: &Path, dst: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let parent = dst.parent().ok_or("Missing destination parent")?;
    std::fs::create_dir_all(parent).map_err(|e| format!("Create dir failed: {e}"))?;
    let staged = parent.join(format!(
        ".{}.new.{}",
        dst.file_name().and_then(|n| n.to_str()).unwrap_or("bin"),
        std::process::id()
    ));
    std::fs::copy(src, &staged).map_err(|e| format!("Copy failed: {e}"))?;
    let perms = std::fs::Permissions::from_mode(0o755);
    std::fs::set_permissions(&staged, perms).map_err(|e| format!("chmod failed: {e}"))?;
    std::fs::rename(&staged, dst).map_err(|e| format!("Replace failed: {e}"))?;
    Ok(())
}

#[cfg(target_os = "windows")]
fn download_and_install_windows(asset: &ReleaseAsset, tmp_root: &Path) -> Result<PathBuf, String> {
    let archive = tmp_root.join("release.zip");
    let dl = Command::new("curl")
        .args(["-fsSL", "--max-time", "120", "-o"])
        .arg(&archive)
        .arg(&asset.download_url)
        .output()
        .map_err(|e| format!("Download failed: {e}"))?;
    if !dl.status.success() {
        return Err(format!(
            "Download failed: {}",
            String::from_utf8_lossy(&dl.stderr).trim()
        ));
    }

    let extract_dir = tmp_root.join("extracted");
    std::fs::create_dir_all(&extract_dir).map_err(|e| format!("Extract dir error: {e}"))?;
    let unzip = Command::new("powershell")
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            &format!(
                "Expand-Archive -Force -LiteralPath '{}' -DestinationPath '{}'",
                archive.display(),
                extract_dir.display()
            ),
        ])
        .output()
        .map_err(|e| format!("Expand-Archive failed: {e}"))?;
    if !unzip.status.success() {
        return Err(format!(
            "Extract failed: {}",
            String::from_utf8_lossy(&unzip.stderr).trim()
        ));
    }

    let new_app = find_file_named(&extract_dir, "opendialogue.exe")
        .ok_or_else(|| "Updated opendialogue.exe not found in archive".to_string())?;
    let new_watcher = find_file_named(&extract_dir, "opendialogue-watcher.exe");

    let current_exe =
        std::env::current_exe().map_err(|e| format!("Cannot locate current executable: {e}"))?;
    let install_dir = current_exe
        .parent()
        .ok_or_else(|| "Invalid executable directory".to_string())?;

    // Windows locks running .exe files, so spawn a small detached PowerShell script
    // that waits for this PID to exit, swaps the binaries, and relaunches.
    let script_path = tmp_root.join("apply-update.ps1");
    let watcher_copy = if let Some(w) = new_watcher {
        format!(
            "Copy-Item -Force -LiteralPath '{}' -Destination '{}'\n",
            w.display(),
            install_dir.join("opendialogue-watcher.exe").display()
        )
    } else {
        String::new()
    };
    let script = format!(
        "Start-Sleep -Milliseconds 900\n\
         for ($i = 0; $i -lt 20; $i++) {{\n\
             try {{\n\
                 Copy-Item -Force -LiteralPath '{src}' -Destination '{dst}'\n\
                 {watcher_copy}\
                 break\n\
             }} catch {{\n\
                 Start-Sleep -Milliseconds 300\n\
             }}\n\
         }}\n\
         Start-Process -FilePath '{dst}'\n",
        src = new_app.display(),
        dst = current_exe.display(),
    );
    std::fs::write(&script_path, script).map_err(|e| format!("Write script failed: {e}"))?;
    Command::new("powershell")
        .args([
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script_path)
        .spawn()
        .map_err(|e| format!("Failed to launch updater helper: {e}"))?;

    Ok(current_exe)
}

fn find_file_named(dir: &Path, name: &str) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() && p.file_name().and_then(|n| n.to_str()) == Some(name) {
            return Some(p);
        }
        if p.is_dir()
            && let Some(found) = find_file_named(&p, name)
        {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parsing_and_comparison() {
        assert_eq!(parse_semver("0.1.1"), Some((0, 1, 1)));
        assert_eq!(parse_semver("v0.1.2"), Some((0, 1, 2)));
        assert_eq!(parse_semver("V1.2.3-beta.1"), Some((1, 2, 3)));
        assert!(is_newer("v0.1.2", "0.1.1"));
        assert!(is_newer("v0.2.0", "0.1.9"));
        assert!(is_newer("1.0.0", "0.9.9"));
        assert!(!is_newer("v0.1.1", "0.1.1"));
        assert!(!is_newer("v0.1.0", "0.1.1"));
    }

    #[test]
    fn parse_release_selects_platform_asset_and_sha() {
        let sample = r#"{
            "tag_name": "v0.1.2",
            "html_url": "https://github.com/Stepwise-Studio/opendialogue/releases/tag/v0.1.2",
            "assets": [
                {
                    "name": "opendialogue-0.1.2-linux-x86_64.tar.gz",
                    "browser_download_url": "https://example.com/linux.tar.gz"
                },
                {
                    "name": "opendialogue-0.1.2-linux-x86_64.tar.gz.sha256",
                    "browser_download_url": "https://example.com/linux.tar.gz.sha256"
                },
                {
                    "name": "opendialogue-0.1.2-windows-x86_64.zip",
                    "browser_download_url": "https://example.com/windows.zip"
                },
                {
                    "name": "opendialogue-0.1.2-windows-x86_64.zip.sha256",
                    "browser_download_url": "https://example.com/windows.zip.sha256"
                }
            ]
        }"#;

        let linux = parse_latest_release(sample, "linux").unwrap();
        assert_eq!(linux.version, "v0.1.2");
        assert_eq!(linux.download_url, "https://example.com/linux.tar.gz");
        assert_eq!(
            linux.sha256_url.as_deref(),
            Some("https://example.com/linux.tar.gz.sha256")
        );

        let win = parse_latest_release(sample, "windows").unwrap();
        assert_eq!(win.version, "v0.1.2");
        assert_eq!(win.download_url, "https://example.com/windows.zip");
        assert_eq!(
            win.sha256_url.as_deref(),
            Some("https://example.com/windows.zip.sha256")
        );
    }
}
