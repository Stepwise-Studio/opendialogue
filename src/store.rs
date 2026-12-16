//! Local meeting library. One SQLite file under the user's data dir.
//! Schema: meetings plus their transcript segments, and tags
//! (`tags` + `meeting_tags` join table, added with IF NOT EXISTS so
//! existing databases migrate in place).

use rusqlite::{Connection, Result};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct Meeting {
    pub id: i64,
    pub title: String,
    pub started_at: String,
    pub duration_secs: i64,
    pub segment_count: i64,
    /// Tag names for this meeting, sorted alphabetically.
    pub tags: Vec<String>,
    /// Full tag details (name, colour key, icon key) for pills;
    /// `tags` mirrors their names.
    pub tag_details: Vec<TagDetail>,
}

/// One assigned tag with its optional colour/icon keys (empty
/// strings mean the plain default look).
#[derive(Debug, Clone, PartialEq)]
pub struct TagDetail {
    pub name: String,
    pub color: String,
    pub icon: String,
}

/// A tag row for pickers and the Settings tag list.
#[derive(Debug, Clone, PartialEq)]
pub struct TagInfo {
    pub id: i64,
    pub name: String,
    pub count: usize,
    pub color: String,
    pub icon: String,
}

#[derive(Debug, Clone)]
pub struct Segment {
    /// DB row id (0 for a not-yet-saved segment passed to add_segment).
    pub id: i64,
    pub meeting_id: i64,
    pub speaker: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
}

pub fn data_dir() -> PathBuf {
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

/// An `OPENDIALOGUE_*` env var with fallback to its legacy `NEVERLAND_*` name.
pub fn env_or_legacy(new: &str, old: &str) -> Option<String> {
    std::env::var(new)
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var(old).ok())
}

pub fn open() -> Result<Connection> {
    let dir = data_dir();
    std::fs::create_dir_all(&dir).ok();
    let conn = Connection::open(dir.join("meetings.db"))?;
    init_schema(&conn)?;
    Ok(conn)
}

fn init_schema(conn: &Connection) -> Result<()> {
    // Cascading deletes on the join table need FK enforcement, which
    // is off by default and per-connection in SQLite.
    conn.pragma_update(None, "foreign_keys", &"ON")?;
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS meetings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            started_at TEXT NOT NULL,
            duration_secs INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            speaker TEXT NOT NULL,
            start_secs REAL NOT NULL,
            end_secs REAL NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tags (
            id INTEGER PRIMARY KEY,
            name TEXT UNIQUE NOT NULL COLLATE NOCASE
        );
        CREATE TABLE IF NOT EXISTS meeting_tags (
            meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
            PRIMARY KEY (meeting_id, tag_id)
        );
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_segments_meeting ON segments(meeting_id, start_secs);
        CREATE INDEX IF NOT EXISTS idx_meeting_tags_tag ON meeting_tags(tag_id, meeting_id);
        ",
    )?;
    // Tags gained optional colour/icon keys after first release.
    // The ALTER errors once a column exists; that is expected.
    let _ = conn.execute("ALTER TABLE tags ADD COLUMN color TEXT NOT NULL DEFAULT ''", []);
    let _ = conn.execute("ALTER TABLE tags ADD COLUMN icon TEXT NOT NULL DEFAULT ''", []);
    Ok(())
}

/// Read one app setting (profile name, avatar path, ...). None
/// when unset.
pub fn get_setting(conn: &Connection, key: &str) -> Option<String> {
    conn.query_row(
        "SELECT value FROM app_settings WHERE key = ?1",
        rusqlite::params![key],
        |row| row.get(0),
    )
    .ok()
    .filter(|v: &String| !v.is_empty())
}

/// Write one app setting. An empty value removes the key.
pub fn set_setting(conn: &Connection, key: &str, value: &str) -> Result<()> {
    if value.is_empty() {
        conn.execute("DELETE FROM app_settings WHERE key = ?1", rusqlite::params![key])?;
    } else {
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?1, ?2) \
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            rusqlite::params![key, value],
        )?;
    }
    Ok(())
}

/// Settings key for the "Auto-detect meetings" watcher toggle.
/// Stored value is `1` (on) or `0` (off); a missing key means ON,
/// preserving pre-toggle behavior. The app also mirrors this to
/// `auto-detect.txt` in the data dir for the watcher binary, which
/// reads the file instead of opening SQLite on every poll.
pub const AUTO_DETECT_SETTING: &str = "auto_detect_meetings";

/// Parse a stored boolean setting. Recognizes `1`/`true`/`on` and
/// `0`/`false`/`off` (case-insensitive); anything else, including a
/// missing key, yields `default`.
pub fn parse_flag(value: Option<&str>, default: bool) -> bool {
    match value.map(|v| v.trim().to_lowercase()) {
        Some(v) if v == "1" || v == "true" || v == "on" || v == "yes" => true,
        Some(v) if v == "0" || v == "false" || v == "off" || v == "no" => false,
        _ => default,
    }
}

/// The auto-detect toggle: ON unless explicitly stored off.
pub fn auto_detect_enabled(conn: &Connection) -> bool {
    parse_flag(get_setting(conn, AUTO_DETECT_SETTING).as_deref(), true)
}

/// Persist the auto-detect toggle. Always writes an explicit
/// `1`/`0` (never deletes), so OFF survives even though a missing
/// key would mean ON.
pub fn set_auto_detect_enabled(conn: &Connection, on: bool) -> Result<()> {
    set_setting(conn, AUTO_DETECT_SETTING, if on { "1" } else { "0" })
}

/// All app_settings whose key starts with `prefix`.
pub fn settings_with_prefix(conn: &Connection, prefix: &str) -> Vec<(String, String)> {
    let like = format!("{prefix}%");
    let Ok(mut stmt) =
        conn.prepare("SELECT key, value FROM app_settings WHERE key LIKE ?1")
    else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(rusqlite::params![like], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    }) else {
        return Vec::new();
    };
    rows.filter_map(Result::ok).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeetingSort {
    Newest,
    Oldest,
    Longest,
    Shortest,
    TitleAsc,
}

impl MeetingSort {
    fn order_clause(self) -> &'static str {
        match self {
            MeetingSort::Newest => "m.started_at DESC, m.id DESC",
            MeetingSort::Oldest => "m.started_at ASC, m.id ASC",
            MeetingSort::Longest => "m.duration_secs DESC, m.started_at DESC, m.id DESC",
            MeetingSort::Shortest => "m.duration_secs ASC, m.started_at DESC, m.id DESC",
            MeetingSort::TitleAsc => "m.title COLLATE NOCASE ASC, m.id ASC",
        }
    }
}

/// Escape LIKE wildcards so user search text matches literally.
fn like_pattern(search: &str) -> String {
    let mut pattern = String::with_capacity(search.len() + 2);
    pattern.push('%');
    for ch in search.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            pattern.push('\\');
        }
        pattern.push(ch);
    }
    pattern.push('%');
    pattern
}

pub fn list_meetings(conn: &Connection) -> Result<Vec<Meeting>> {
    list_meetings_filtered(conn, "", None, MeetingSort::Newest)
}

/// List meetings matching `search` (title or segment text, case
/// insensitive; empty matches all), optionally restricted to one tag,
/// ordered by `sort`. Each meeting carries its tag names, sorted.
pub fn list_meetings_filtered(
    conn: &Connection,
    search: &str,
    tag_id: Option<i64>,
    sort: MeetingSort,
) -> Result<Vec<Meeting>> {
    let search = search.trim();
    let pattern = (!search.is_empty()).then(|| like_pattern(search));

    let mut clauses: Vec<String> = Vec::new();
    let mut params: Vec<&dyn rusqlite::types::ToSql> = Vec::new();
    if let Some(pattern) = &pattern {
        clauses.push(
            "(m.title LIKE ? ESCAPE '\\' \
             OR EXISTS (SELECT 1 FROM segments s \
                        WHERE s.meeting_id = m.id AND s.text LIKE ? ESCAPE '\\'))"
                .to_string(),
        );
        params.push(pattern);
        params.push(pattern);
    }
    if tag_id.is_some() {
        clauses.push(
            "EXISTS (SELECT 1 FROM meeting_tags mt \
                     WHERE mt.meeting_id = m.id AND mt.tag_id = ?)"
                .to_string(),
        );
        params.push(&tag_id);
    }
    let where_clause = if clauses.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", clauses.join(" AND "))
    };
    let sql = format!(
        "SELECT m.id, m.title, m.started_at, m.duration_secs, \
                (SELECT COUNT(*) FROM segments s WHERE s.meeting_id = m.id) \
         FROM meetings m{where_clause} ORDER BY {} LIMIT 1000",
        sort.order_clause()
    );

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(params.iter()), |r| {
        Ok(Meeting {
            id: r.get(0)?,
            title: r.get(1)?,
            started_at: r.get(2)?,
            duration_secs: r.get(3)?,
            segment_count: r.get(4)?,
            tags: Vec::new(),
            tag_details: Vec::new(),
        })
    })?;
    let mut meetings: Vec<Meeting> = rows.filter_map(Result::ok).collect();
    for meeting in &mut meetings {
        meeting.tag_details = tag_details_for_meeting(conn, meeting.id).unwrap_or_default();
        meeting.tags = meeting
            .tag_details
            .iter()
            .map(|t| t.name.clone())
            .collect();
    }
    Ok(meetings)
}

pub fn create_meeting(conn: &Connection, title: &str, started_at: &str) -> Result<i64> {
    conn.execute(
        "INSERT INTO meetings (title, started_at) VALUES (?1, ?2)",
        rusqlite::params![title, started_at],
    )?;
    Ok(conn.last_insert_rowid())
}

pub fn finish_meeting(conn: &Connection, id: i64, duration_secs: i64) -> Result<()> {
    conn.execute(
        "UPDATE meetings SET duration_secs = ?1 WHERE id = ?2",
        rusqlite::params![duration_secs, id],
    )?;
    Ok(())
}

/// Rename one meeting. An empty or whitespace-only title is ignored
/// so a cleared rename field can never blank a meeting's name.
pub fn rename_meeting(conn: &Connection, id: i64, title: &str) -> Result<()> {
    let title = title.trim();
    if title.is_empty() {
        return Ok(());
    }
    conn.execute(
        "UPDATE meetings SET title = ?1 WHERE id = ?2",
        rusqlite::params![title, id],
    )?;
    Ok(())
}

/// Delete one meeting with its segments and tag assignments.
/// Children are removed explicitly so the result does not depend
/// on the foreign-keys pragma being on for this connection.
pub fn delete_meeting(conn: &Connection, id: i64) -> Result<()> {
    conn.execute(
        "DELETE FROM segments WHERE meeting_id = ?1",
        rusqlite::params![id],
    )?;
    conn.execute(
        "DELETE FROM meeting_tags WHERE meeting_id = ?1",
        rusqlite::params![id],
    )?;
    conn.execute("DELETE FROM meetings WHERE id = ?1", rusqlite::params![id])?;
    Ok(())
}

pub fn add_segment(conn: &Connection, seg: &Segment) -> Result<i64> {
    conn.execute(
        "INSERT INTO segments (meeting_id, speaker, start_secs, end_secs, text) VALUES (?1, ?2, ?3, ?4, ?5)",
        rusqlite::params![seg.meeting_id, seg.speaker, seg.start_secs, seg.end_secs, seg.text],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Delete one segment by row id (used to retract an echo copy that a
/// later, authoritative channel segment replaces).
pub fn delete_segment(conn: &Connection, segment_id: i64) -> Result<()> {
    conn.execute(
        "DELETE FROM segments WHERE id = ?1",
        rusqlite::params![segment_id],
    )?;
    Ok(())
}

pub fn list_segments(conn: &Connection, meeting_id: i64) -> Result<Vec<Segment>> {
    let mut stmt = conn.prepare(
        "SELECT id, meeting_id, speaker, start_secs, end_secs, text FROM segments WHERE meeting_id = ?1 ORDER BY start_secs, id",
    )?;
    let rows = stmt.query_map(rusqlite::params![meeting_id], |r| {
        Ok(Segment {
            id: r.get(0)?,
            meeting_id: r.get(1)?,
            speaker: r.get(2)?,
            start_secs: r.get(3)?,
            end_secs: r.get(4)?,
            text: r.get(5)?,
        })
    })?;
    Ok(rows.filter_map(Result::ok).collect())
}

/// All tags with their meeting counts and colour/icon keys, sorted
/// by name. Tags with no meetings report a count of 0.
pub fn list_tags(conn: &Connection) -> Result<Vec<TagInfo>> {
    let mut stmt = conn.prepare(
        "SELECT t.id, t.name, COUNT(mt.meeting_id), t.color, t.icon \
         FROM tags t LEFT JOIN meeting_tags mt ON mt.tag_id = t.id \
         GROUP BY t.id, t.name, t.color, t.icon \
         ORDER BY t.name COLLATE NOCASE ASC, t.id ASC",
    )?;
    let rows = stmt.query_map([], |r| {
        Ok(TagInfo {
            id: r.get(0)?,
            name: r.get(1)?,
            count: r.get::<_, i64>(2)?.max(0) as usize,
            color: r.get(3)?,
            icon: r.get(4)?,
        })
    })?;
    Ok(rows.filter_map(Result::ok).collect())
}

/// Create a tag, returning its id. The name is trimmed; matching is
/// case-insensitive, so creating "Work" then "work" returns the first
/// tag's id and keeps the first casing. A blank name is ignored and
/// returns -1 (never a valid row id).
pub fn create_tag(conn: &Connection, name: &str) -> Result<i64> {
    create_tag_with_style(conn, name, "", "")
}

/// Create a tag with optional colour/icon keys, returning its id.
/// When the name already exists (case-insensitive), non-empty keys
/// update the existing tag's style; the first casing is kept.
pub fn create_tag_with_style(
    conn: &Connection,
    name: &str,
    color: &str,
    icon: &str,
) -> Result<i64> {
    let name = name.trim();
    if name.is_empty() {
        return Ok(-1);
    }
    conn.execute(
        "INSERT OR IGNORE INTO tags (name, color, icon) VALUES (?1, ?2, ?3)",
        rusqlite::params![name, color, icon],
    )?;
    let id: i64 = conn.query_row(
        "SELECT id FROM tags WHERE name = ?1 COLLATE NOCASE",
        rusqlite::params![name],
        |r| r.get(0),
    )?;
    if !color.is_empty() || !icon.is_empty() {
        conn.execute(
            "UPDATE tags SET color = CASE WHEN ?2 = '' THEN color ELSE ?2 END, \
             icon = CASE WHEN ?3 = '' THEN icon ELSE ?3 END WHERE id = ?1",
            rusqlite::params![id, color, icon],
        )?;
    }
    Ok(id)
}

/// Rename/restyle an existing tag.
pub fn update_tag_with_style(
    conn: &Connection,
    id: i64,
    name: &str,
    color: &str,
    icon: &str,
) -> Result<()> {
    let name = name.trim();
    if name.is_empty() {
        return Ok(());
    }
    conn.execute(
        "UPDATE tags SET name = ?2, color = ?3, icon = ?4 WHERE id = ?1",
        rusqlite::params![id, name, color, icon],
    )?;
    Ok(())
}

/// Full tag details for one meeting, sorted alphabetically.
pub fn tag_details_for_meeting(conn: &Connection, meeting_id: i64) -> Result<Vec<TagDetail>> {
    let mut stmt = conn.prepare(
        "SELECT t.name, t.color, t.icon FROM tags t \
         JOIN meeting_tags mt ON mt.tag_id = t.id \
         WHERE mt.meeting_id = ?1 ORDER BY t.name COLLATE NOCASE ASC, t.id ASC",
    )?;
    let rows = stmt.query_map(rusqlite::params![meeting_id], |r| {
        Ok(TagDetail {
            name: r.get(0)?,
            color: r.get(1)?,
            icon: r.get(2)?,
        })
    })?;
    Ok(rows.filter_map(Result::ok).collect())
}

/// Delete a tag and every meeting assignment for it.
pub fn delete_tag(conn: &Connection, id: i64) -> Result<()> {
    // Remove assignments explicitly so the cascade holds even on a
    // connection where foreign_keys was never enabled.
    conn.execute(
        "DELETE FROM meeting_tags WHERE tag_id = ?1",
        rusqlite::params![id],
    )?;
    conn.execute("DELETE FROM tags WHERE id = ?1", rusqlite::params![id])?;
    Ok(())
}

/// Tag names for one meeting, sorted alphabetically.
pub fn tags_for_meeting(conn: &Connection, meeting_id: i64) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(
        "SELECT t.name FROM tags t \
         JOIN meeting_tags mt ON mt.tag_id = t.id \
         WHERE mt.meeting_id = ?1 ORDER BY t.name COLLATE NOCASE ASC, t.id ASC",
    )?;
    let rows = stmt.query_map(rusqlite::params![meeting_id], |r| r.get::<_, String>(0))?;
    Ok(rows.filter_map(Result::ok).collect())
}

/// Replace a meeting's tag set with `tag_ids`. Duplicate ids and ids
/// that do not exist (or a missing meeting) are silently skipped.
pub fn set_meeting_tags(conn: &Connection, meeting_id: i64, tag_ids: &[i64]) -> Result<()> {
    conn.execute(
        "DELETE FROM meeting_tags WHERE meeting_id = ?1",
        rusqlite::params![meeting_id],
    )?;
    for tag_id in tag_ids {
        if *tag_id <= 0 {
            continue;
        }
        conn.execute(
            "INSERT OR IGNORE INTO meeting_tags (meeting_id, tag_id) \
             SELECT ?1, ?2 \
             WHERE EXISTS (SELECT 1 FROM meetings WHERE id = ?1) \
               AND EXISTS (SELECT 1 FROM tags WHERE id = ?2)",
            rusqlite::params![meeting_id, tag_id],
        )?;
    }
    Ok(())
}

/// Add one tag to a meeting, keeping its existing tags. Duplicate
/// assignments and unknown ids are silently skipped (group assign).
pub fn add_meeting_tag(conn: &Connection, meeting_id: i64, tag_id: i64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO meeting_tags (meeting_id, tag_id) \
         SELECT ?1, ?2 \
         WHERE EXISTS (SELECT 1 FROM meetings WHERE id = ?1) \
           AND EXISTS (SELECT 1 FROM tags WHERE id = ?2)",
        rusqlite::params![meeting_id, tag_id],
    )?;
    Ok(())
}

fn format_mmss(secs: f64) -> String {
    let total = if secs.is_finite() && secs > 0.0 {
        secs as i64
    } else {
        0
    };
    format!("{:02}:{:02}", total / 60, total % 60)
}

fn format_duration(duration_secs: i64) -> String {
    let total = duration_secs.max(0);
    if total >= 3600 {
        format!("{}:{:02}:{:02}", total / 3600, (total % 3600) / 60, total % 60)
    } else {
        format!("{:02}:{:02}", total / 60, total % 60)
    }
}

fn meeting_meta(conn: &Connection, id: i64) -> Option<(String, String, i64)> {
    conn.query_row(
        "SELECT title, started_at, duration_secs FROM meetings WHERE id = ?1",
        rusqlite::params![id],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )
    .ok()
}

/// Highlight colour keys accepted in `segfmt-<id>` values.
pub const SEG_HL_COLORS: [&str; 4] = ["amber", "rose", "sky", "green"];

fn seg_hl_from_token(token: &str) -> Option<&'static str> {
    SEG_HL_COLORS.iter().copied().find(|c| *c == token)
}

/// One atomic styled interval of a segment's text. `start`/`end` are
/// byte offsets into the segment text; `end` may be `usize::MAX` for a
/// legacy whole-text span that has not been clamped to a text length
/// yet. Spans are stored sorted, non-overlapping and merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SegSpan {
    pub start: usize,
    pub end: usize,
    pub bold: bool,
    pub italic: bool,
    pub hl: Option<&'static str>,
}

impl SegSpan {
    pub fn is_styled(&self) -> bool {
        self.bold || self.italic || self.hl.is_some()
    }

    fn same_flags(&self, other: &SegSpan) -> bool {
        self.bold == other.bold && self.italic == other.italic && self.hl == other.hl
    }

    fn flag_tokens(&self) -> Vec<String> {
        let mut tokens: Vec<String> = Vec::new();
        if self.bold {
            tokens.push("b".to_string());
        }
        if self.italic {
            tokens.push("i".to_string());
        }
        if let Some(hl) = self.hl {
            tokens.push(format!("hl-{hl}"));
        }
        tokens
    }
}

fn parse_seg_flags(text: &str) -> (bool, bool, Option<&'static str>) {
    let (mut bold, mut italic, mut hl) = (false, false, None);
    for token in text.split(',') {
        match token.trim() {
            "b" => bold = true,
            "i" => italic = true,
            t => {
                if let Some(c) = t.strip_prefix("hl-").and_then(seg_hl_from_token) {
                    hl = Some(c);
                }
            }
        }
    }
    (bold, italic, hl)
}

/// Formatting state of one byte range, for capsule button highlights.
/// `hl` is `Some(Some(colour))` when every byte has that colour,
/// `Some(None)` when no byte is highlighted, `None` when mixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegRangeState {
    pub all_bold: bool,
    pub all_italic: bool,
    pub hl: Option<Option<&'static str>>,
}

/// Per-segment formatting parsed from app_settings (`segfmt-<id>`).
///
/// v2 value: `;`-separated `start..end:flags` entries with byte
/// offsets, e.g. `0..12:b,i;20..30:hl-amber` (flags are comma tokens
/// `b` / `i` / `hl-amber|hl-rose|hl-sky|hl-green`).
///
/// Backward compat: a legacy v1 value with no `..` (`b,i,hl-rose`)
/// parses as one span over the whole text (`0..usize::MAX`).
/// Overlapping entries are unioned by splitting at every edge.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SegFmt {
    pub spans: Vec<SegSpan>,
}

impl SegFmt {
    pub fn is_default(&self) -> bool {
        self.spans.iter().all(|s| !s.is_styled())
    }

    pub fn from_setting_value(value: &str) -> Self {
        let value = value.trim();
        if value.is_empty() {
            return SegFmt::default();
        }
        if value.contains("..") {
            let mut raw: Vec<SegSpan> = Vec::new();
            for entry in value.split(';') {
                let Some((range, flags)) = entry.split_once(':') else {
                    continue;
                };
                let Some((start, end)) = range.split_once("..") else {
                    continue;
                };
                let (Ok(start), Ok(end)) = (start.trim().parse(), end.trim().parse()) else {
                    continue;
                };
                let (bold, italic, hl) = parse_seg_flags(flags);
                if bold || italic || hl.is_some() {
                    raw.push(SegSpan {
                        start,
                        end,
                        bold,
                        italic,
                        hl,
                    });
                }
            }
            let mut fmt = SegFmt { spans: raw };
            fmt.normalize_unbounded();
            fmt
        } else {
            let (bold, italic, hl) = parse_seg_flags(value);
            if !bold && !italic && hl.is_none() {
                SegFmt::default()
            } else {
                SegFmt {
                    spans: vec![SegSpan {
                        start: 0,
                        end: usize::MAX,
                        bold,
                        italic,
                        hl,
                    }],
                }
            }
        }
    }

    pub fn to_setting_value(&self) -> String {
        // A lone legacy whole-text span round-trips in v1 form.
        if self.spans.len() == 1 && self.spans[0].start == 0 && self.spans[0].end == usize::MAX {
            return self.spans[0].flag_tokens().join(",");
        }
        self.spans
            .iter()
            .filter(|s| s.is_styled() && s.end > s.start)
            .map(|s| format!("{}..{}:{}", s.start, s.end, s.flag_tokens().join(",")))
            .collect::<Vec<_>>()
            .join(";")
    }
}

impl SegFmt {
    /// Full partition of `[0, text_len)` into atomic spans (unstyled
    /// gaps included as default spans), split at every stored span
    /// edge and at `extra_bounds`, with adjacent equal flags merged.
    /// Overlapping stored spans union their flags; for `hl` the last
    /// covering span wins.
    fn partition(&self, text_len: usize, extra_bounds: &[usize]) -> Vec<SegSpan> {
        if text_len == 0 {
            return Vec::new();
        }
        let mut bounds: std::collections::BTreeSet<usize> =
            [0usize, text_len].into_iter().collect();
        for b in extra_bounds {
            bounds.insert((*b).min(text_len));
        }
        for s in &self.spans {
            if s.start < text_len {
                bounds.insert(s.start);
                bounds.insert(s.end.min(text_len));
            }
        }
        let split_at: std::collections::BTreeSet<usize> =
            extra_bounds.iter().map(|b| (*b).min(text_len)).collect();
        let bounds: Vec<usize> = bounds.into_iter().collect();
        let mut out: Vec<SegSpan> = Vec::new();
        for w in bounds.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a >= b {
                continue;
            }
            let mut span = SegSpan {
                start: a,
                end: b,
                ..Default::default()
            };
            for s in &self.spans {
                if s.start <= a && a < s.end {
                    span.bold |= s.bold;
                    span.italic |= s.italic;
                    if s.hl.is_some() {
                        span.hl = s.hl;
                    }
                }
            }
            // Never merge across a caller-requested split point:
            // range edits and range-state queries rely on spans
            // ending exactly at their range edges.
            match out.last_mut() {
                Some(last)
                    if last.end == a && !split_at.contains(&a) && last.same_flags(&span) =>
                {
                    last.end = b
                }
                _ => out.push(span),
            }
        }
        out
    }

    fn from_partition(part: Vec<SegSpan>) -> SegFmt {
        SegFmt {
            spans: part.into_iter().filter(|s| s.is_styled()).collect(),
        }
    }

    /// Split at every edge and merge adjacent equal flags, keeping
    /// `usize::MAX` ends (used right after parsing v2 overlaps).
    fn normalize_unbounded(&mut self) {
        let domain = self.spans.iter().map(|s| s.end).max().unwrap_or(0);
        *self = Self::from_partition(self.partition(domain, &[]));
    }

    /// Clamp every span to `[0, text_len)` and re-merge.
    pub fn normalize(&mut self, text_len: usize) {
        *self = Self::from_partition(self.partition(text_len, &[]));
    }

    /// Styled spans clamped to `[0, text_len)`, sorted and merged.
    /// Unstyled gaps are not included.
    pub fn styled_spans(&self, text_len: usize) -> Vec<SegSpan> {
        Self::from_partition(self.partition(text_len, &[])).spans
    }

    fn apply_flag(
        &mut self,
        text_len: usize,
        range: (usize, usize),
        set: impl Fn(&SegSpan) -> bool,
        apply: impl Fn(&mut SegSpan, bool),
    ) {
        let (s, e) = (range.0.min(text_len), range.1.min(text_len));
        if s >= e {
            self.normalize(text_len);
            return;
        }
        let mut part = self.partition(text_len, &[s, e]);
        let inside: Vec<bool> = part
            .iter()
            .map(|p| p.start >= s && p.end <= e)
            .collect();
        let all = inside.iter().any(|i| *i)
            && part
                .iter()
                .zip(&inside)
                .filter(|(_, i)| **i)
                .all(|(p, _)| set(p));
        for (p, i) in part.iter_mut().zip(&inside) {
            if *i {
                apply(p, !all);
            }
        }
        // Re-merge after the edit, then keep only styled spans.
        let mut merged: Vec<SegSpan> = Vec::new();
        for p in part {
            match merged.last_mut() {
                Some(last) if last.end == p.start && last.same_flags(&p) => last.end = p.end,
                _ => merged.push(p),
            }
        }
        *self = Self::from_partition(merged);
    }

    /// Toggle bold over `range`: remove it when every byte in the
    /// range is already bold, otherwise add it over the whole range.
    pub fn toggle_bold(&mut self, text_len: usize, range: (usize, usize)) {
        self.apply_flag(text_len, range, |p| p.bold, |p, v| p.bold = v);
    }

    /// Toggle italic over `range` (same semantics as `toggle_bold`).
    pub fn toggle_italic(&mut self, text_len: usize, range: (usize, usize)) {
        self.apply_flag(text_len, range, |p| p.italic, |p, v| p.italic = v);
    }

    /// Set highlight `hl` over `range`; when every byte already has
    /// exactly that colour, clear the highlight over the range.
    pub fn toggle_highlight(&mut self, text_len: usize, range: (usize, usize), hl: &'static str) {
        let state = self.range_state(text_len, range);
        let clear = state.hl == Some(Some(hl));
        self.apply_flag(
            text_len,
            range,
            |p| p.hl == Some(hl),
            move |p, _| p.hl = if clear { None } else { Some(hl) },
        );
    }

    pub fn range_state(&self, text_len: usize, range: (usize, usize)) -> SegRangeState {
        let (s, e) = (range.0.min(text_len), range.1.min(text_len));
        if s >= e {
            return SegRangeState {
                all_bold: false,
                all_italic: false,
                hl: Some(None),
            };
        }
        let part = self.partition(text_len, &[s, e]);
        let inside: Vec<&SegSpan> = part
            .iter()
            .filter(|p| p.start >= s && p.end <= e)
            .collect();
        let mut hl_values: Vec<Option<&'static str>> = Vec::new();
        for p in &inside {
            if !hl_values.contains(&p.hl) {
                hl_values.push(p.hl);
            }
        }
        SegRangeState {
            all_bold: !inside.is_empty() && inside.iter().all(|p| p.bold),
            all_italic: !inside.is_empty() && inside.iter().all(|p| p.italic),
            hl: if hl_values.len() == 1 {
                Some(hl_values[0])
            } else {
                None
            },
        }
    }
}

fn load_seg_formats(conn: &Connection) -> std::collections::HashMap<i64, SegFmt> {
    let mut map = std::collections::HashMap::new();
    for (key, value) in settings_with_prefix(conn, "segfmt-") {
        let Some(rest) = key.strip_prefix("segfmt-") else {
            continue;
        };
        let Ok(seg_id) = rest.trim().parse::<i64>() else {
            continue;
        };
        let fmt = SegFmt::from_setting_value(&value);
        if !fmt.is_default() {
            map.insert(seg_id, fmt);
        }
    }
    map
}

/// Wrap segment text for Markdown: bold `**`, italic `*`, both
/// `***`, highlight `==` outermost. Each atomic styled interval is
/// wrapped separately; unformatted text is unchanged. Span edges are
/// snapped to char boundaries so a hand-edited value can never slice
/// inside a character.
fn apply_seg_fmt(text: &str, fmt: &SegFmt) -> String {
    if text.is_empty() || fmt.is_default() {
        return text.to_string();
    }
    fn snap_down(text: &str, mut i: usize) -> usize {
        while i > 0 && !text.is_char_boundary(i) {
            i -= 1;
        }
        i
    }
    fn snap_up(text: &str, mut i: usize) -> usize {
        while i < text.len() && !text.is_char_boundary(i) {
            i += 1;
        }
        i
    }
    let mut out = String::new();
    let mut cursor = 0usize;
    for span in fmt.styled_spans(text.len()) {
        let a = snap_down(text, span.start.min(text.len())).max(cursor);
        let b = snap_up(text, span.end.min(text.len())).max(a);
        if a > cursor {
            out.push_str(&text[cursor..a]);
        }
        if b > a {
            let core = &text[a..b];
            let mut wrapped = match (span.bold, span.italic) {
                (true, true) => format!("***{core}***"),
                (true, false) => format!("**{core}**"),
                (false, true) => format!("*{core}*"),
                (false, false) => core.to_string(),
            };
            if span.hl.is_some() {
                wrapped = format!("=={wrapped}==");
            }
            out.push_str(&wrapped);
            cursor = b;
        }
    }
    out.push_str(&text[cursor..]);
    out
}

/// Markdown export: heading, meta lines, then segments grouped by
/// speaker (speakers in first-appearance order) under `###` headings.
/// None for a missing id.
pub fn export_meeting_md(conn: &Connection, id: i64) -> Option<String> {
    let (title, started_at, duration_secs) = meeting_meta(conn, id)?;
    let mut out = String::new();
    out.push_str(&format!("# {title}\n\n"));
    out.push_str(&format!("- Date: {started_at}\n"));
    out.push_str(&format!("- Duration: {}\n", format_duration(duration_secs)));
    let tags = tags_for_meeting(conn, id).unwrap_or_default();
    if !tags.is_empty() {
        out.push_str(&format!("- Tags: {}\n", tags.join(", ")));
    }
    out.push('\n');

    let mut groups: Vec<(String, Vec<Segment>)> = Vec::new();
    for seg in list_segments(conn, id).unwrap_or_default() {
        match groups.iter_mut().find(|(speaker, _)| *speaker == seg.speaker) {
            Some((_, segs)) => segs.push(seg),
            None => groups.push((seg.speaker.clone(), vec![seg])),
        }
    }
    let seg_formats = load_seg_formats(conn);
    for (speaker, segs) in &groups {
        out.push_str(&format!("### {speaker}\n\n"));
        for seg in segs {
            let text = match seg_formats.get(&seg.id) {
                Some(fmt) => apply_seg_fmt(&seg.text, fmt),
                None => seg.text.clone(),
            };
            out.push_str(&format!("- [{}] {}\n", format_mmss(seg.start_secs), text));
        }
        out.push('\n');
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_meeting_and_segment() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Design sync", "2026-12-10T12:00:00").unwrap();
        add_segment(
            &conn,
            &Segment {
                id: 0,
                meeting_id: id,
                speaker: "You".into(),
                start_secs: 0.0,
                end_secs: 2.5,
                text: "Hello everyone".into(),
            },
        )
        .unwrap();
        let meetings = list_meetings(&conn).unwrap();
        assert_eq!(meetings.len(), 1);
        assert_eq!(meetings[0].title, "Design sync");
        let segs = list_segments(&conn, id).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "Hello everyone");
    }

    #[test]
    fn rename_meeting_updates_title_and_ignores_blank() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Old name", "2026-12-10T12:00:00").unwrap();
        let other = create_meeting(&conn, "Untouched", "2026-12-10T13:00:00").unwrap();
        rename_meeting(&conn, id, "  New name  ").unwrap();
        rename_meeting(&conn, id, "   ").unwrap();
        let meetings = list_meetings(&conn).unwrap();
        let renamed = meetings.iter().find(|m| m.id == id).unwrap();
        assert_eq!(renamed.title, "New name");
        let untouched = meetings.iter().find(|m| m.id == other).unwrap();
        assert_eq!(untouched.title, "Untouched");
    }

    #[test]
    fn delete_meeting_removes_rows_and_assignments() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "To delete", "2026-12-10T12:00:00").unwrap();
        let keep = create_meeting(&conn, "Keep", "2026-12-10T13:00:00").unwrap();
        let tag = create_tag(&conn, "interview").unwrap();
        set_meeting_tags(&conn, id, &[tag]).unwrap();
        add_segment(
            &conn,
            &Segment {
                id: 0,
                meeting_id: id,
                speaker: "You".into(),
                start_secs: 0.0,
                end_secs: 2.5,
                text: "Delete me".into(),
            },
        )
        .unwrap();
        delete_meeting(&conn, id).unwrap();
        let meetings = list_meetings(&conn).unwrap();
        assert_eq!(meetings.len(), 1);
        assert_eq!(meetings[0].id, keep);
        assert!(list_segments(&conn, id).unwrap().is_empty());
        assert!(tags_for_meeting(&conn, id).unwrap().is_empty());
    }

    #[test]
    fn tag_style_roundtrip_and_defaults() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        // Re-running schema init (the ALTER migrations) is harmless.
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Styled", "2026-12-10T12:00:00").unwrap();
        let tag = create_tag_with_style(&conn, "interview", "sky", "mic").unwrap();
        set_meeting_tags(&conn, id, &[tag]).unwrap();
        let tags = list_tags(&conn).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0].color, "sky");
        assert_eq!(tags[0].icon, "mic");
        assert_eq!(tags[0].count, 1);
        let details = tag_details_for_meeting(&conn, id).unwrap();
        assert_eq!(details.len(), 1);
        assert_eq!(details[0].name, "interview");
        assert_eq!(details[0].color, "sky");
        assert_eq!(details[0].icon, "mic");
        // Restyling an existing tag updates its keys, keeps casing.
        let again = create_tag_with_style(&conn, "Interview", "rose", "").unwrap();
        assert_eq!(again, tag);
        let tags = list_tags(&conn).unwrap();
        assert_eq!(tags[0].name, "interview");
        assert_eq!(tags[0].color, "rose");
        assert_eq!(tags[0].icon, "mic");
        // Plain creation leaves empty style keys.
        create_tag(&conn, "plain").unwrap();
        let plain = list_tags(&conn)
            .unwrap()
            .into_iter()
            .find(|t| t.name == "plain")
            .unwrap();
        assert!(plain.color.is_empty() && plain.icon.is_empty());
    }

    #[test]
    fn delete_segment_removes_only_that_row() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Sync", "2026-12-10T12:00:00").unwrap();
        let seg = |text: &str| Segment {
            id: 0,
            meeting_id: id,
            speaker: "You".into(),
            start_secs: 0.0,
            end_secs: 1.0,
            text: text.into(),
        };
        let first = add_segment(&conn, &seg("echo copy")).unwrap();
        let second = add_segment(&conn, &seg("real line")).unwrap();
        assert!(second > first);
        delete_segment(&conn, first).unwrap();
        let segs = list_segments(&conn, id).unwrap();
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "real line");
    }

    fn seg(meeting_id: i64, speaker: &str, start_secs: f64, text: &str) -> Segment {
        Segment {
            id: 0,
            meeting_id,
            speaker: speaker.into(),
            start_secs,
            end_secs: start_secs + 1.0,
            text: text.into(),
        }
    }

    #[test]
    fn tag_create_dedupes_case_insensitively_and_ignores_blank() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let work = create_tag(&conn, "Work").unwrap();
        assert!(work > 0);
        assert_eq!(create_tag(&conn, "  work  ").unwrap(), work);
        assert_eq!(create_tag(&conn, "WORK").unwrap(), work);
        assert_eq!(create_tag(&conn, "   ").unwrap(), -1);
        assert_eq!(create_tag(&conn, "").unwrap(), -1);
        let tags = list_tags(&conn).unwrap();
        assert_eq!(tags.len(), 1);
        assert_eq!(
            tags[0],
            TagInfo {
                id: work,
                name: "Work".to_string(),
                count: 0,
                color: String::new(),
                icon: String::new(),
            }
        );
    }

    #[test]
    fn tags_appear_sorted_on_meeting_and_replace_set_works() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Sync", "2026-12-10T12:00:00").unwrap();
        let work = create_tag(&conn, "Work").unwrap();
        let alpha = create_tag(&conn, "Alpha").unwrap();
        set_meeting_tags(&conn, id, &[work, alpha, work]).unwrap();
        assert_eq!(
            tags_for_meeting(&conn, id).unwrap(),
            vec!["Alpha".to_string(), "Work".to_string()]
        );
        let meetings = list_meetings(&conn).unwrap();
        assert_eq!(meetings[0].tags, vec!["Alpha".to_string(), "Work".to_string()]);
        assert_eq!(
            list_tags(&conn).unwrap(),
            vec![
                TagInfo {
                    id: alpha,
                    name: "Alpha".to_string(),
                    count: 1,
                    color: String::new(),
                    icon: String::new(),
                },
                TagInfo {
                    id: work,
                    name: "Work".to_string(),
                    count: 1,
                    color: String::new(),
                    icon: String::new(),
                },
            ]
        );
        // Replace-set: only Work remains; unknown ids are skipped.
        set_meeting_tags(&conn, id, &[9999, work]).unwrap();
        assert_eq!(tags_for_meeting(&conn, id).unwrap(), vec!["Work".to_string()]);
        set_meeting_tags(&conn, id, &[]).unwrap();
        assert!(tags_for_meeting(&conn, id).unwrap().is_empty());
        // Add-one (group assign): keeps existing tags, idempotent,
        // and unknown tag or meeting ids are skipped.
        add_meeting_tag(&conn, id, work).unwrap();
        add_meeting_tag(&conn, id, alpha).unwrap();
        add_meeting_tag(&conn, id, alpha).unwrap();
        add_meeting_tag(&conn, id, 9999).unwrap();
        add_meeting_tag(&conn, 9999, work).unwrap();
        assert_eq!(
            tags_for_meeting(&conn, id).unwrap(),
            vec!["Alpha".to_string(), "Work".to_string()]
        );
    }

    #[test]
    fn app_settings_roundtrip_and_empty_clears() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        assert_eq!(get_setting(&conn, "profile_name"), None);
        set_setting(&conn, "profile_name", "Akhil").unwrap();
        assert_eq!(get_setting(&conn, "profile_name").as_deref(), Some("Akhil"));
        set_setting(&conn, "profile_name", "A. Kumar").unwrap();
        assert_eq!(get_setting(&conn, "profile_name").as_deref(), Some("A. Kumar"));
        set_setting(&conn, "profile_name", "").unwrap();
        assert_eq!(get_setting(&conn, "profile_name"), None);
    }

    #[test]
    fn auto_detect_defaults_on_and_persists_off() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        // Missing key means ON (pre-toggle behavior).
        assert!(auto_detect_enabled(&conn));
        assert!(parse_flag(None, true));
        assert!(!parse_flag(None, false));
        assert!(parse_flag(Some("1"), false));
        assert!(parse_flag(Some("TRUE"), false));
        assert!(!parse_flag(Some("0"), true));
        assert!(!parse_flag(Some("off"), true));
        assert!(parse_flag(Some("junk"), true));
        set_auto_detect_enabled(&conn, false).unwrap();
        assert_eq!(get_setting(&conn, AUTO_DETECT_SETTING).as_deref(), Some("0"));
        assert!(!auto_detect_enabled(&conn));
        set_auto_detect_enabled(&conn, true).unwrap();
        assert_eq!(get_setting(&conn, AUTO_DETECT_SETTING).as_deref(), Some("1"));
        assert!(auto_detect_enabled(&conn));
    }

    #[test]
    fn delete_tag_removes_tag_and_assignments() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Sync", "2026-12-10T12:00:00").unwrap();
        let work = create_tag(&conn, "Work").unwrap();
        let keep = create_tag(&conn, "Keep").unwrap();
        set_meeting_tags(&conn, id, &[work, keep]).unwrap();
        delete_tag(&conn, work).unwrap();
        assert_eq!(tags_for_meeting(&conn, id).unwrap(), vec!["Keep".to_string()]);
        assert_eq!(
            list_tags(&conn).unwrap(),
            vec![TagInfo {
                id: keep,
                name: "Keep".to_string(),
                count: 1,
                color: String::new(),
                icon: String::new(),
            }]
        );
        let meetings = list_meetings(&conn).unwrap();
        assert_eq!(meetings[0].tags, vec!["Keep".to_string()]);
    }

    #[test]
    fn filter_by_tag_and_search() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let tagged = create_meeting(&conn, "Planning", "2026-12-10T12:00:00").unwrap();
        let other = create_meeting(&conn, "Retro", "2026-12-10T13:00:00").unwrap();
        add_segment(&conn, &seg(tagged, "You", 0.0, "discuss the roadmap")).unwrap();
        add_segment(&conn, &seg(other, "You", 0.0, "roadmap again")).unwrap();
        let work = create_tag(&conn, "Work").unwrap();
        set_meeting_tags(&conn, tagged, &[work]).unwrap();

        let by_tag = list_meetings_filtered(&conn, "", Some(work), MeetingSort::Newest).unwrap();
        assert_eq!(by_tag.len(), 1);
        assert_eq!(by_tag[0].id, tagged);

        // Search matches segment text, case-insensitively.
        let by_text = list_meetings_filtered(&conn, "ROADMAP", None, MeetingSort::Newest).unwrap();
        assert_eq!(by_text.len(), 2);
        let by_title = list_meetings_filtered(&conn, "retro", None, MeetingSort::Newest).unwrap();
        assert_eq!(by_title.len(), 1);
        assert_eq!(by_title[0].id, other);
        // LIKE wildcards in the query match literally, not as patterns.
        let wildcard = list_meetings_filtered(&conn, "%", None, MeetingSort::Newest).unwrap();
        assert!(wildcard.is_empty());
        // Tag filter and search combine.
        let combined =
            list_meetings_filtered(&conn, "roadmap", Some(work), MeetingSort::Newest).unwrap();
        assert_eq!(combined.len(), 1);
        assert_eq!(combined[0].id, tagged);
        assert!(list_meetings_filtered(&conn, "roadmap", Some(work), MeetingSort::Newest)
            .unwrap()[0]
            .tags
            .contains(&"Work".to_string()));
    }

    #[test]
    fn sort_orders_longest_shortest_title_and_dates() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let beta = create_meeting(&conn, "Beta", "2026-12-10T12:00:00").unwrap();
        let alpha = create_meeting(&conn, "alpha", "2026-12-10T13:00:00").unwrap();
        let gamma = create_meeting(&conn, "Gamma", "2026-12-10T11:00:00").unwrap();
        finish_meeting(&conn, beta, 300).unwrap();
        finish_meeting(&conn, alpha, 60).unwrap();
        finish_meeting(&conn, gamma, 180).unwrap();
        let ids = |sort: MeetingSort| -> Vec<i64> {
            list_meetings_filtered(&conn, "", None, sort)
                .unwrap()
                .iter()
                .map(|m| m.id)
                .collect()
        };
        assert_eq!(ids(MeetingSort::Newest), vec![alpha, beta, gamma]);
        assert_eq!(ids(MeetingSort::Oldest), vec![gamma, beta, alpha]);
        assert_eq!(ids(MeetingSort::Longest), vec![beta, gamma, alpha]);
        assert_eq!(ids(MeetingSort::Shortest), vec![alpha, gamma, beta]);
        assert_eq!(ids(MeetingSort::TitleAsc), vec![alpha, beta, gamma]);
        // list_meetings stays the Newest, unfiltered wrapper.
        assert_eq!(
            list_meetings(&conn).unwrap().iter().map(|m| m.id).collect::<Vec<_>>(),
            ids(MeetingSort::Newest)
        );
    }

    #[test]
    fn export_md_contains_meta_and_segments() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Design sync", "2026-12-10T12:00:00").unwrap();
        finish_meeting(&conn, id, 125).unwrap();
        add_segment(&conn, &seg(id, "You", 0.0, "Hello everyone")).unwrap();
        add_segment(&conn, &seg(id, "Speaker 1", 65.0, "Thanks for coming")).unwrap();
        add_segment(&conn, &seg(id, "You", 70.0, "Let us start")).unwrap();
        let work = create_tag(&conn, "Work").unwrap();
        set_meeting_tags(&conn, id, &[work]).unwrap();

        let md = export_meeting_md(&conn, id).unwrap();
        assert!(md.contains("# Design sync"), "{md}");
        assert!(md.contains("2026-12-10T12:00:00"), "{md}");
        assert!(md.contains("02:05"), "{md}");
        assert!(md.contains("### You"), "{md}");
        assert!(md.contains("### Speaker 1"), "{md}");
        assert!(md.contains("- [00:00] Hello everyone"), "{md}");
        assert!(md.contains("- [01:05] Thanks for coming"), "{md}");
        // Grouped by speaker: both You lines sit under the one You heading,
        // before the Speaker 1 heading (first-appearance order).
        let you_at = md.find("### You").unwrap();
        let speaker_at = md.find("### Speaker 1").unwrap();
        let second_you = md.find("Let us start").unwrap();
        assert!(you_at < second_you && second_you < speaker_at, "{md}");

        assert!(export_meeting_md(&conn, 9999).is_none());
    }

    #[test]
    fn export_md_applies_segment_formatting() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Fmt", "2026-12-10T12:00:00").unwrap();
        let bold = add_segment(&conn, &seg(id, "You", 0.0, "bold line")).unwrap();
        let both = add_segment(&conn, &seg(id, "You", 2.0, "both line")).unwrap();
        let hl = add_segment(&conn, &seg(id, "You", 4.0, "highlighted")).unwrap();
        let plain = add_segment(&conn, &seg(id, "You", 6.0, "plain line")).unwrap();
        set_setting(&conn, &format!("segfmt-{bold}"), "b").unwrap();
        set_setting(&conn, &format!("segfmt-{both}"), "b,i,hl-rose").unwrap();
        set_setting(&conn, &format!("segfmt-{hl}"), "hl-amber").unwrap();
        let md = export_meeting_md(&conn, id).unwrap();
        assert!(md.contains("- [00:00] **bold line**"), "{md}");
        assert!(md.contains("- [00:02] ==***both line***=="), "{md}");
        assert!(md.contains("- [00:04] ==highlighted=="), "{md}");
        assert!(md.contains("- [00:06] plain line"), "{md}");
        // Clearing the setting (empty value deletes the key) restores plain text.
        set_setting(&conn, &format!("segfmt-{bold}"), "").unwrap();
        let md = export_meeting_md(&conn, id).unwrap();
        assert!(md.contains("- [00:00] bold line"), "{md}");
        let _ = plain;
    }

    #[test]
    fn export_formatting_wraps_styled_ranges() {
        let conn = Connection::open_in_memory().unwrap();
        init_schema(&conn).unwrap();
        let id = create_meeting(&conn, "Ranges", "2026-12-10T12:00:00").unwrap();
        // Partial bold over "hello" only.
        let partial = add_segment(&conn, &seg(id, "You", 0.0, "hello world")).unwrap();
        // Overlapping bold+italic and highlight ranges split into
        // atomic intervals: 0..3 bi, 3..5 bi+hl, 5..8 hl.
        let overlap = add_segment(&conn, &seg(id, "You", 2.0, "abcdefgh")).unwrap();
        set_setting(&conn, &format!("segfmt-{partial}"), "0..5:b").unwrap();
        set_setting(&conn, &format!("segfmt-{overlap}"), "0..5:b,i;3..8:hl-rose").unwrap();
        let md = export_meeting_md(&conn, id).unwrap();
        assert!(md.contains("- [00:00] **hello** world"), "{md}");
        assert!(md.contains("- [00:02] ***abc***==***de***====fgh=="), "{md}");
    }

    #[test]
    fn segfmt_v2_parse_serialize_roundtrip_and_legacy_compat() {
        // v2 round-trip.
        let fmt = SegFmt::from_setting_value("0..12:b,i;20..30:hl-amber");
        assert_eq!(fmt.to_setting_value(), "0..12:b,i;20..30:hl-amber");
        assert_eq!(
            fmt.styled_spans(40),
            vec![
                SegSpan { start: 0, end: 12, bold: true, italic: true, hl: None },
                SegSpan { start: 20, end: 30, bold: false, italic: false, hl: Some("amber") },
            ]
        );
        // Legacy v1 parses as one whole-text span and clamps to the text.
        let legacy = SegFmt::from_setting_value("b,i,hl-rose");
        assert_eq!(legacy.to_setting_value(), "b,i,hl-rose");
        assert_eq!(
            legacy.styled_spans(9),
            vec![SegSpan { start: 0, end: 9, bold: true, italic: true, hl: Some("rose") }]
        );
        // Garbage entries are skipped, never a partial panic.
        let junk = SegFmt::from_setting_value("x..y:b;;5:b;hl-purple");
        assert!(junk.is_default(), "{junk:?}");
        assert!(SegFmt::from_setting_value("").is_default());
    }

    #[test]
    fn segfmt_toggle_and_highlight_over_ranges() {
        let mut fmt = SegFmt::default();
        // Bold a partial range, then toggling the same range removes it.
        fmt.toggle_bold(11, (0, 5));
        assert_eq!(fmt.to_setting_value(), "0..5:b");
        fmt.toggle_bold(11, (0, 5));
        assert!(fmt.is_default());
        // Toggling a range that is only partly bold bolds all of it.
        fmt.toggle_bold(11, (0, 5));
        fmt.toggle_bold(11, (3, 8));
        assert_eq!(fmt.to_setting_value(), "0..8:b");
        // Highlight over a sub-range, then the same colour clears it.
        fmt.toggle_highlight(11, (2, 6), "sky");
        assert_eq!(fmt.to_setting_value(), "0..2:b;2..6:b,hl-sky;6..8:b");
        assert_eq!(fmt.range_state(11, (2, 6)).hl, Some(Some("sky")));
        assert_eq!(fmt.range_state(11, (0, 11)).hl, None);
        fmt.toggle_highlight(11, (2, 6), "sky");
        assert_eq!(fmt.to_setting_value(), "0..8:b");
        // Range state for capsule buttons.
        let st = fmt.range_state(11, (0, 8));
        assert!(st.all_bold && !st.all_italic && st.hl == Some(None));
        let st = fmt.range_state(11, (6, 11));
        assert!(!st.all_bold && st.hl == Some(None));
    }

    fn init_schema_migrates_pre_tag_database() {
        let conn = Connection::open_in_memory().unwrap();
        // Schema as it existed before tags: no tags tables at all.
        conn.execute_batch(
            "CREATE TABLE meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                started_at TEXT NOT NULL,
                duration_secs INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                speaker TEXT NOT NULL,
                start_secs REAL NOT NULL,
                end_secs REAL NOT NULL,
                text TEXT NOT NULL
            );",
        )
        .unwrap();
        let id = create_meeting(&conn, "Legacy", "2026-12-09T09:00:00").unwrap();
        init_schema(&conn).unwrap();
        let meetings = list_meetings(&conn).unwrap();
        assert_eq!(meetings.len(), 1);
        assert_eq!(meetings[0].id, id);
        assert!(meetings[0].tags.is_empty());
        let tag = create_tag(&conn, "Legacy tag").unwrap();
        set_meeting_tags(&conn, id, &[tag]).unwrap();
        assert_eq!(
            tags_for_meeting(&conn, id).unwrap(),
            vec!["Legacy tag".to_string()]
        );
    }
}
