//! Asset source combining GPUI Kit's bundled assets with our embedded
//! Hugeicons glyphs (free set) under `icons/huge/`.

use gpui_kit::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const HUGE: [(&str, &[u8]); 62] = [
    ("icons/huge/plus.svg", include_bytes!("assets/huge/plus.svg")),
    ("icons/huge/mic.svg", include_bytes!("assets/huge/mic.svg")),
    ("icons/huge/volume.svg", include_bytes!("assets/huge/volume.svg")),
    ("icons/huge/refresh.svg", include_bytes!("assets/huge/refresh.svg")),
    (
        "icons/huge/alert-circle.svg",
        include_bytes!("assets/huge/alert-circle.svg"),
    ),
    (
        "icons/huge/chevron-up.svg",
        include_bytes!("assets/huge/chevron-up.svg"),
    ),
    ("icons/huge/search.svg", include_bytes!("assets/huge/search.svg")),
    ("icons/huge/clock.svg", include_bytes!("assets/huge/clock.svg")),
    ("icons/huge/copy.svg", include_bytes!("assets/huge/copy.svg")),
    (
        "icons/huge/settings.svg",
        include_bytes!("assets/huge/settings.svg"),
    ),
    ("icons/huge/stop.svg", include_bytes!("assets/huge/stop.svg")),
    ("icons/huge/wave.svg", include_bytes!("assets/huge/wave.svg")),
    ("icons/huge/record.svg", include_bytes!("assets/huge/record.svg")),
    (
        "icons/huge/calendar.svg",
        include_bytes!("assets/huge/calendar.svg"),
    ),
    ("icons/huge/play.svg", include_bytes!("assets/huge/play.svg")),
    ("icons/huge/speaker.svg", include_bytes!("assets/huge/speaker.svg")),
    ("icons/huge/doc.svg", include_bytes!("assets/huge/doc.svg")),
    ("icons/huge/pause.svg", include_bytes!("assets/huge/pause.svg")),
    ("icons/huge/user.svg", include_bytes!("assets/huge/user.svg")),
    ("icons/huge/chevron.svg", include_bytes!("assets/huge/chevron.svg")),
    (
        "icons/huge/chevron-left.svg",
        include_bytes!("assets/huge/chevron-left.svg"),
    ),
    ("icons/huge/tag.svg", include_bytes!("assets/huge/tag.svg")),
    (
        "icons/huge/chevron-down.svg",
        include_bytes!("assets/huge/chevron-down.svg"),
    ),
    ("icons/huge/timer.svg", include_bytes!("assets/huge/timer.svg")),
    ("icons/huge/pencil.svg", include_bytes!("assets/huge/pencil.svg")),
    ("icons/huge/logo.svg", include_bytes!("assets/huge/logo.svg")),
    // Row actions: official Hugeicons FileDownload (export) and
    // Delete02 (trash), same source set as the icons above.
    ("icons/huge/download.svg", include_bytes!("assets/huge/download.svg")),
    ("icons/huge/trash.svg", include_bytes!("assets/huge/trash.svg")),
    // Selection checkbox tick: official Hugeicons Check, stroked bolder (2.5).
    ("icons/huge/check.svg", include_bytes!("assets/huge/check.svg")),
    // Back arrow with tail: official Hugeicons ArrowLeft02.
    ("icons/huge/arrow-left.svg", include_bytes!("assets/huge/arrow-left.svg")),
    // Cancel cross: official Hugeicons Cancel01.
    ("icons/huge/cancel.svg", include_bytes!("assets/huge/cancel.svg")),
    // Settings nav: official Hugeicons Keyboard.
    ("icons/huge/keyboard.svg", include_bytes!("assets/huge/keyboard.svg")),
    // Tag icons: official Hugeicons glyphs for meeting categories
    // (work, study, exam, interview, calls, ideas, review, ...).
    ("icons/huge/briefcase.svg", include_bytes!("assets/huge/briefcase.svg")),
    ("icons/huge/users.svg", include_bytes!("assets/huge/users.svg")),
    ("icons/huge/book.svg", include_bytes!("assets/huge/book.svg")),
    ("icons/huge/graduation.svg", include_bytes!("assets/huge/graduation.svg")),
    ("icons/huge/notebook.svg", include_bytes!("assets/huge/notebook.svg")),
    ("icons/huge/presentation.svg", include_bytes!("assets/huge/presentation.svg")),
    ("icons/huge/video.svg", include_bytes!("assets/huge/video.svg")),
    ("icons/huge/phone.svg", include_bytes!("assets/huge/phone.svg")),
    ("icons/huge/bulb.svg", include_bytes!("assets/huge/bulb.svg")),
    ("icons/huge/chat.svg", include_bytes!("assets/huge/chat.svg")),
    ("icons/huge/headphones.svg", include_bytes!("assets/huge/headphones.svg")),
    ("icons/huge/globe.svg", include_bytes!("assets/huge/globe.svg")),
    ("icons/huge/folder.svg", include_bytes!("assets/huge/folder.svg")),
    ("icons/huge/star.svg", include_bytes!("assets/huge/star.svg")),
    ("icons/huge/clipboard.svg", include_bytes!("assets/huge/clipboard.svg")),
    ("icons/huge/target.svg", include_bytes!("assets/huge/target.svg")),
    ("icons/huge/image.svg", include_bytes!("assets/huge/image.svg")),
    ("icons/huge/zoom-in.svg", include_bytes!("assets/huge/zoom-in.svg")),
    ("icons/huge/zoom-out.svg", include_bytes!("assets/huge/zoom-out.svg")),
    // Bundled avatar presets: DiceBear Bears + Landscape,
    // five each, under avatars/<key>.svg.
    ("avatars/dicebear-bears-01.svg", include_bytes!("assets/avatars/dicebear-bears-01.svg")),
    ("avatars/dicebear-bears-02.svg", include_bytes!("assets/avatars/dicebear-bears-02.svg")),
    ("avatars/dicebear-bears-03.svg", include_bytes!("assets/avatars/dicebear-bears-03.svg")),
    ("avatars/dicebear-bears-04.svg", include_bytes!("assets/avatars/dicebear-bears-04.svg")),
    ("avatars/dicebear-bears-05.svg", include_bytes!("assets/avatars/dicebear-bears-05.svg")),
    ("avatars/dicebear-landscape-01.svg", include_bytes!("assets/avatars/dicebear-landscape-01.svg")),
    ("avatars/dicebear-landscape-02.svg", include_bytes!("assets/avatars/dicebear-landscape-02.svg")),
    ("avatars/dicebear-landscape-03.svg", include_bytes!("assets/avatars/dicebear-landscape-03.svg")),
    ("avatars/dicebear-landscape-04.svg", include_bytes!("assets/avatars/dicebear-landscape-04.svg")),
    ("avatars/dicebear-landscape-05.svg", include_bytes!("assets/avatars/dicebear-landscape-05.svg")),
    // Home hero background photo (user-supplied, salvaged + upscaled
    // from a corrupt JPEG download; see progress §61).
    ("hero-bg.jpg", include_bytes!("assets/hero-bg.jpg"))
];

pub struct CombinedAssets {
    inner: gpui_kit::assets::Assets,
}

impl CombinedAssets {
    pub fn new() -> Self {
        Self {
            inner: gpui_kit::assets::Assets,
        }
    }
}

impl AssetSource for CombinedAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if let Some((_, bytes)) = HUGE.iter().find(|(p, _)| *p == path) {
            return Ok(Some(Cow::Borrowed(bytes)));
        }
        self.inner.load(path)
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut out = self.inner.list(path)?;
        if path == "icons/huge" {
            out.extend(HUGE.iter().map(|(p, _)| SharedString::from(*p)));
        }
        Ok(out)
    }
}

pub fn huge_icon(name: &str, size: f32, color: Hsla) -> AnyElement {
    // `svg()`, not `img()`: GPUI's image element rasterizes SVG assets
    // without applying the text color, so `currentColor` strokes fell
    // back to black. The SVG element substitutes `currentColor` with
    // the text color, which is what makes the tint work.
    svg()
        .path(format!("icons/huge/{name}.svg"))
        .size(px(size))
        .flex_shrink_0()
        .text_color(color)
        .into_any_element()
}

/// Decoded bundled preset avatar by key (`avatars/<key>.svg`).
/// GPUI's `svg()` element tints artwork to a single colour (it
/// is meant for monochrome glyphs), so multicolour avatars go
/// through the image element instead, which rasterizes the SVG
/// with its colours intact. Decoded images are cached.
pub fn avatar_image(key: &str) -> Option<Arc<gpui_kit::Image>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<gpui_kit::Image>>>> = OnceLock::new();
    let path = format!("avatars/{key}.svg");
    let bytes = HUGE.iter().find(|(p, _)| *p == path).map(|(_, b)| *b)?;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().ok()?;
    if let Some(img) = guard.get(key) {
        return Some(img.clone());
    }
    let img = Arc::new(gpui_kit::Image::from_bytes(
        gpui_kit::ImageFormat::Svg,
        bytes.to_vec(),
    ));
    guard.insert(key.to_string(), img.clone());
    Some(img)
}

/// Decoded home-hero background photo (`hero-bg.jpg`), cached.
/// Returns None only if the bundled bytes fail to decode.
pub fn hero_bg_image() -> Option<Arc<gpui_kit::Image>> {
    static CACHE: OnceLock<Option<Arc<gpui_kit::Image>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let bytes = HUGE.iter().find(|(p, _)| *p == "hero-bg.jpg").map(|(_, b)| *b)?;
            Some(Arc::new(gpui_kit::Image::from_bytes(
                gpui_kit::ImageFormat::Jpeg,
                bytes.to_vec(),
            )))
        })
        .clone()
}
