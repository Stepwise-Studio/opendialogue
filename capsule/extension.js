import St from 'gi://St';
import Clutter from 'gi://Clutter';
import GLib from 'gi://GLib';
import Gio from 'gi://Gio';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

function resolveDataDir() {
    const modern = GLib.build_filenamev([
        GLib.get_home_dir(), '.local', 'share', 'opendialogue',
    ]);
    const legacy = GLib.build_filenamev([
        GLib.get_home_dir(), '.local', 'share', 'neverland-meetings',
    ]);
    const exists = p =>
        Gio.File.new_for_path(GLib.build_filenamev([p, 'capsule-state.json'])).query_exists(null);
    if (exists(modern))
        return modern;
    if (exists(legacy))
        return legacy;
    return modern;
}
const DATA_DIR = resolveDataDir();
const STATE_PATH = GLib.build_filenamev([DATA_DIR, 'capsule-state.json']);
const STOP_PATH = GLib.build_filenamev([DATA_DIR, 'capsule-stop']);
const PAUSE_PATH = GLib.build_filenamev([DATA_DIR, 'capsule-pause']);
const POS_PATH = GLib.build_filenamev([DATA_DIR, 'capsule-pos.json']);
// Temporary design-review mode: while this file exists the pill
// stays on screen cycling demo states. Delete to remove.
const PREVIEW_PATH = GLib.build_filenamev([DATA_DIR, 'capsule-preview']);

const POLL_MS = 100;
const WAVE_TICK_MS = 33;
const BARS = 24;

const PILL_STYLE =
    'background-color: rgba(24,24,27,0.92);' +
    'border: 1px solid rgba(255,255,255,0.10);' +
    'border-radius: 24px;' +
    'padding: 7px;';
const CLOSE_STYLE =
    'background-color: rgba(255,255,255,0.10);border-radius:15px;padding:0px;';
const PAUSE_STYLE =
    'background-color: transparent;border: 1px solid rgba(255,255,255,0.30);' +
    'border-radius:15px;padding:0px;';
const STOP_STYLE = 'background-color:#e11d48;border-radius:15px;padding:0px;';
const BAR_STYLE = 'background-color:rgba(244,244,245,0.92);border-radius:2px;';
const BAR_STYLE_PAUSED = 'background-color:rgba(244,244,245,0.32);border-radius:2px;';
const TIME_STYLE =
    'color:#a1a1aa;font-size:12px;font-weight:600;letter-spacing:-0.5px;' +
    'font-feature-settings:"tnum" 1;';

function fmtTime(secs) {
    const s = Math.max(0, Math.floor(secs || 0));
    const p2 = n => String(n).padStart(2, '0');
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (h > 0)
        return `${h}:${p2(m)}:${p2(s % 60)}`;
    return `${p2(m)}:${p2(s % 60)}`;
}

function circleButton(style) {
    const btn = new St.Button({style});
    btn.set_width(30);
    btn.set_height(30);
    return btn;
}



export default class OpenDialogueCapsuleExtension extends Extension {
    enable() {
        this._drag = null;
        this._dismissed = false;
        this._wasRecording = false;
        this._pausedShown = null;
        this._lastPauseClickSec = 0;
        this._timeShown = null;
        this._level = 0;
        this._barFloats = new Array(BARS).fill(3);
        this._history = new Array(BARS).fill(0);
        this._barAlphas = new Array(BARS).fill(-1);
        this._lastPushSec = 0;
        this._barsPaused = false;
        this._previewStart = 0;
        this._dragGrab = null;
        this._savedPos = this._readJson(POS_PATH);
        this._stateFile = Gio.File.new_for_path(STATE_PATH);
        this._previewFile = Gio.File.new_for_path(PREVIEW_PATH);

        this._pill = new St.Bin({reactive: true, style: PILL_STYLE});
        const row = new St.BoxLayout({style: 'spacing:10px;'});
        this._pill.set_child(row);

        this._closeBtn = circleButton(CLOSE_STYLE);
        this._closeBtn.set_y_align(Clutter.ActorAlign.CENTER);
        // Official Hugeicons cancel glyph (stroke thickened to 2.5).
        this._closeBtn.add_child(this._hugeIcon('cancel', 14));
        // Buttons act on PRESS, not StButton's 'clicked': in this
        // shell build the clicked signal never reaches us (no log
        // evidence of it firing), so press handling is the reliable
        // path and also feels instant.
        this._closeBtn.connect('button-press-event', () => {
            log('[opendialogue-capsule] close press (hide only)');
            this._dismissed = true;
            this._pill.hide();
            return Clutter.EVENT_STOP;
        });
        row.add_child(this._closeBtn);

        // Animated level waves, T3 voice-input style: a row of thin
        // bars whose heights follow the live level with fast attack
        // and gentle decay, updated on their own 20 fps timer.
        this._wave = new St.BoxLayout({style: 'spacing:3px;'});
        this._wave.set_height(24);
        this._wave.set_y_align(Clutter.ActorAlign.CENTER);
        this._bars = [];
        for (let i = 0; i < BARS; i++) {
            const bar = new St.Bin({style: BAR_STYLE});
            bar.set_width(3);
            bar.set_height(3);
            bar.set_y_align(Clutter.ActorAlign.CENTER);
            this._wave.add_child(bar);
            this._bars.push(bar);
        }
        row.add_child(this._wave);

        this._time = new St.Label({text: '00:00', style: TIME_STYLE});
        this._time.set_y_align(Clutter.ActorAlign.CENTER);
        row.add_child(this._time);

        this._pauseBtn = circleButton(PAUSE_STYLE);
        this._pauseBtn.set_y_align(Clutter.ActorAlign.CENTER);
        // Official Hugeicons pause/play glyphs.
        this._pauseGlyphBox = new St.Widget({layout_manager: new Clutter.BinLayout()});
        this._pauseGlyphBox.set_width(16);
        this._pauseGlyphBox.set_height(16);
        this._pauseGlyphBox.set_x_align(Clutter.ActorAlign.CENTER);
        this._pauseGlyphBox.set_y_align(Clutter.ActorAlign.CENTER);
        this._pauseBtn.add_child(this._pauseGlyphBox);
        this._pauseIcon = this._hugeIcon('pause', 17);
        // Play's triangle mass sits left of its bounding box, so
        // nudge it right for optical centring.
        this._playIcon = this._hugeIcon('play', 17, 'margin-left:1px;');
        this._pauseGlyphBox.add_child(this._pauseIcon);
        this._pauseGlyphBox.add_child(this._playIcon);
        this._setPauseGlyph(false);
        this._pauseBtn.connect('button-press-event', () => {
            // Optimistic feedback: flip the glyph now, tell the app
            // the desired state explicitly, and let the state poll
            // reconcile. (A blind 'toggle' write coalesces double
            // clicks into nothing and gives no visible response.)
            const desired = !this._pausedShown;
            this._pausedShown = desired;
            this._lastPauseClickSec = GLib.get_monotonic_time() / 1000000;
            this._setPauseGlyph(desired);
            this._setBarsPaused(desired);
            log(`[opendialogue-capsule] pause press -> ${desired ? 'pause' : 'resume'}`);
            this._writeFile(PAUSE_PATH, desired ? 'pause' : 'resume');
            return Clutter.EVENT_STOP;
        });
        row.add_child(this._pauseBtn);

        this._stopBtn = new St.Button({style: STOP_STYLE});
        this._stopBtn.set_width(30);
        this._stopBtn.set_height(30);
        this._stopBtn.set_y_align(Clutter.ActorAlign.CENTER);
        this._stopBtn.add_child(this._hugeIcon('stop', 13));
        this._stopBtn.connect('button-press-event', () => {
            log('[opendialogue-capsule] stop press');
            if (!this._preview) {
                this._writeFile(STOP_PATH, 'stop');
            } else {
                this._preview = false;
                this._deleteFile(PREVIEW_PATH);
                this._pill.hide();
            }
            return Clutter.EVENT_STOP;
        });
        row.add_child(this._stopBtn);

        // Grab cursors: pill body drags, buttons keep pointer.
        this._pill.set_cursor_type(Clutter.CursorType.GRAB);
        this._closeBtn.set_cursor_type(Clutter.CursorType.POINTER);
        this._pauseBtn.set_cursor_type(Clutter.CursorType.POINTER);
        this._stopBtn.set_cursor_type(Clutter.CursorType.POINTER);
        this._pill.connect('enter-event', () => {
            if (!this._drag)
                this._pill.set_cursor_type(Clutter.CursorType.GRAB);
        });
        this._pill.connect('leave-event', () => {
            if (!this._drag)
                this._pill.set_cursor_type(Clutter.CursorType.DEFAULT);
        });
        this._pill.connect('button-press-event', (actor, event) => {
            if (this._isButtonSource(event))
                return Clutter.EVENT_PROPAGATE;
            const [x, y] = event.get_coords();
            this._drag = {dx: x - this._pill.x, dy: y - this._pill.y};
            // Explicit stage grab (the shell's own drag pattern):
            // without it, motion delivery stops the moment the
            // pointer leaves the pill and the drag freezes mid-move.
            this._dragGrab = global.stage.grab(this._pill);
            this._pill.set_cursor_type(Clutter.CursorType.GRABBING);
            return Clutter.EVENT_STOP;
        });
        this._pill.connect('motion-event', (actor, event) => {
            if (!this._drag)
                return Clutter.EVENT_PROPAGATE;
            const [x, y] = event.get_coords();
            this._place(x - this._drag.dx, y - this._drag.dy);
            return Clutter.EVENT_STOP;
        });
        this._pill.connect('button-release-event', () => {
            if (!this._drag)
                return Clutter.EVENT_PROPAGATE;
            this._drag = null;
            if (this._dragGrab) {
                this._dragGrab.dismiss();
                this._dragGrab = null;
            }
            this._pill.set_cursor_type(Clutter.CursorType.GRAB);
            this._savedPos = {x: this._pill.x, y: this._pill.y};
            this._writeJson(POS_PATH, this._savedPos);
            return Clutter.EVENT_STOP;
        });

        Main.layoutManager.uiGroup.add_child(this._pill);
        this._pill.hide();

        this._timer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, POLL_MS, () => {
            this._poll();
            return GLib.SOURCE_CONTINUE;
        });
        this._waveTimer = GLib.timeout_add(
            GLib.PRIORITY_DEFAULT, WAVE_TICK_MS, () => {
                this._tickWave();
                return GLib.SOURCE_CONTINUE;
            });
    }

    disable() {
        if (this._dragGrab) {
            this._dragGrab.dismiss();
            this._dragGrab = null;
        }
        if (this._timer) {
            GLib.source_remove(this._timer);
            this._timer = null;
        }
        if (this._waveTimer) {
            GLib.source_remove(this._waveTimer);
            this._waveTimer = null;
        }
        if (this._pill) {
            this._pill.destroy();
            this._pill = null;
        }
    }

    _isButtonSource(event) {
        let src = event.get_source();
        while (src && src !== this._pill) {
            if (src === this._closeBtn || src === this._pauseBtn ||
                src === this._stopBtn)
                return true;
            src = src.get_parent();
        }
        return false;
    }

    _readJson(path) {
        try {
            const [, bytes] = Gio.File.new_for_path(path).load_contents(null);
            return JSON.parse(new TextDecoder().decode(bytes));
        } catch (e) {
            return null;
        }
    }

    _writeJson(path, obj) {
        this._writeFile(path, JSON.stringify(obj));
    }

    _writeFile(path, text) {
        try {
            Gio.File.new_for_path(path).replace_contents(
                text, null, false, Gio.FileCreateFlags.NONE, null);
        } catch (e) {
            // Best-effort: the app window buttons always work.
        }
    }

    _deleteFile(path) {
        try {
            Gio.File.new_for_path(path).delete(null);
        } catch (e) {
        }
    }

    _monitorForCentre(cx, cy) {
        let best = null;
        let bestDist = Infinity;
        for (const m of Main.layoutManager.monitors) {
            if (cx >= m.x && cx < m.x + m.width &&
                cy >= m.y && cy < m.y + m.height)
                return m;
            const dx = Math.max(m.x - cx, 0, cx - (m.x + m.width));
            const dy = Math.max(m.y - cy, 0, cy - (m.y + m.height));
            const dist = dx * dx + dy * dy;
            if (dist < bestDist) {
                bestDist = dist;
                best = m;
            }
        }
        return best || Main.layoutManager.primaryMonitor;
    }

    _place(x, y) {
        // Live allocation wins over any cached size (the timer
        // label can change width mid-session); fall back to the
        // preferred size before first allocation.
        let w = this._pill.get_width();
        if (!w)
            [, w] = this._pill.get_preferred_width(-1);
        let h = this._pill.get_height();
        if (!h)
            [, h] = this._pill.get_preferred_height(-1);
        // Clamp inside the monitor holding the pill centre, so
        // the pill can never be parked in the gap between displays.
        const m = this._monitorForCentre(x + w / 2, y + h / 2);
        x = Math.max(m.x, Math.min(x, m.x + m.width - w));
        y = Math.max(m.y, Math.min(y, m.y + m.height - h));
        this._pill.set_position(Math.round(x), Math.round(y));
    }

    _placeDefault() {
        if (this._savedPos && Number.isFinite(this._savedPos.x) &&
            Number.isFinite(this._savedPos.y)) {
            this._place(this._savedPos.x, this._savedPos.y);
            return;
        }
        // Preview mode pins to the first monitor's top centre so
        // the pill is findable regardless of which display is
        // marked primary.
        const m = this._preview
            ? (Main.layoutManager.monitors[0] || Main.layoutManager.primaryMonitor)
            : Main.layoutManager.primaryMonitor;
        const [, natW] = this._pill.get_preferred_width(-1);
        const [, natH] = this._pill.get_preferred_height(-1);
        const x = m.x + Math.round((m.width - natW) / 2);
        const y = this._preview ? m.y + 12 : m.y + m.height - natH - 28;
        this._place(Math.round(x), Math.round(y));
        if (this._preview)
            log(`[opendialogue-capsule] preview pill placed at ${Math.round(x)},${Math.round(y)} on monitor ${m.index ?? '?'} (${m.width}x${m.height})`);
    }

    _hugeIcon(name, size, style = '') {
        const base = this.dir ? this.dir.get_path()
            : GLib.build_filenamev([
                GLib.get_home_dir(), '.local', 'share', 'gnome-shell',
                'extensions', 'opendialogue-capsule@opendialogue',
            ]);
        const file = Gio.File.new_for_path(
            GLib.build_filenamev([base, 'icons', `${name}.svg`]));
        const icon = new St.Icon({
            gicon: new Gio.FileIcon({file}),
            icon_size: size,
            style,
        });
        icon.set_x_align(Clutter.ActorAlign.CENTER);
        icon.set_y_align(Clutter.ActorAlign.CENTER);
        return icon;
    }

    _setPauseGlyph(paused) {
        this._pauseIcon.visible = !paused;
        this._playIcon.visible = paused;
    }

    _setBarsPaused(paused) {
        // Per-bar alpha is computed in _tickWave now (T3-style
        // opacity by sample); paused just dims the whole row there.
        this._barsPaused = paused;
    }

    _tickWave() {
        if (!this._pill.visible)
            return;
        // T3 voice-input waves, replicated from the extracted T3
        // desktop bundle (useEnvironmentSpeechInput chunk): 24
        // bars, newest level sample at the right edge, history
        // shifting left on each new sample (flow right-to-left);
        // each bar scaleY-from-centre with a 0.2 floor; opacity
        // 0.3 + 0.55*sample; a 100ms ease-out transition smoothing
        // between samples (emulated by per-tick easing here, St
        // has no CSS transitions). Adaptations for our inputs:
        // level arrives as RMS via capsule-state at 10Hz, so
        // samples push on the poll cadence and the section-58
        // decibel range normalises RMS to T3's 0..1 level, with a
        // small dead zone so silence sits exactly on the floor
        // instead of shivering. Bar heights live as floats, never
        // read back from the actor (the old get_height()/round()
        // loop had a deadband).
        const now = GLib.get_monotonic_time() / 1000000;
        if (now - this._lastPushSec >= 0.1) {
            this._lastPushSec = now;
            const db = Math.max(-50, Math.min(-6,
                20 * Math.log10(Math.max(this._level, 1e-4))));
            let lvl = Math.max(0, Math.min(1, (db + 46) / 26));
            if (lvl < 0.03)
                lvl = 0;
            this._history.copyWithin(0, 1);
            this._history[BARS - 1] = lvl;
        }
        const dim = this._barsPaused ? 0.35 : 1;
        for (let i = 0; i < BARS; i++) {
            const sample = this._history[i];
            const target = 24 * Math.max(0.2, sample);
            let cur = this._barFloats[i];
            cur += (target - cur) * 0.34;
            if (Math.abs(target - cur) <= 0.5)
                cur = target;
            this._barFloats[i] = cur;
            const bar = this._bars[i];
            const h = Math.max(3, Math.min(24, Math.round(cur)));
            if (h !== bar.get_height())
                bar.set_height(h);
            const alpha = Math.round(
                100 * 0.92 * (0.3 + 0.55 * sample) * dim) / 100;
            if (Math.abs(alpha - this._barAlphas[i]) >= 0.02) {
                this._barAlphas[i] = alpha;
                bar.set_style(
                    `background-color:rgba(244,244,245,${alpha});border-radius:2px;`);
            }
        }
    }

    _poll() {
        // Preview mode (design review): keep the pill on screen
        // cycling demo states until the preview file is removed.
        let preview = false;
        try {
            preview = this._previewFile.query_exists(null);
        } catch (e) {
            preview = false;
        }
        if (preview && !this._preview) {
            this._preview = true;
            this._previewStart = GLib.get_monotonic_time() / 1000000;
            this._dismissed = false;
            this._savedPos = null;
        } else if (!preview && this._preview) {
            this._preview = false;
        }

        let state = null;
        try {
            const [, bytes] = this._stateFile.load_contents(null);
            state = JSON.parse(new TextDecoder().decode(bytes));
        } catch (e) {
            state = null;
        }

        let recording = Boolean(state && state.recording);
        let paused = Boolean(state && state.paused);
        let level = Math.max(state?.mic || 0, state?.sys || 0);
        let secs = state?.secs || 0;

        if (this._preview) {
            const t = GLib.get_monotonic_time() / 1000000 - this._previewStart;
            recording = true;
            paused = Math.floor(t / 4) % 2 === 1;
            level = paused ? 0
                : Math.max(0.004, Math.min(0.12,
                    0.028 + 0.018 * Math.sin(t * 2.3) +
                    0.010 * Math.sin(t * 7.1 + 1.2) +
                    0.006 * Math.sin(t * 13.7)));
            secs = Math.floor(t);
        }

        if (!recording) {
            this._wasRecording = false;
            this._dismissed = false;
            if (this._pill.visible)
                this._pill.hide();
            return;
        }
        if (!this._wasRecording)
            this._dismissed = false;
        this._wasRecording = true;
        if (this._dismissed) {
            if (this._pill.visible)
                this._pill.hide();
            return;
        }
        if (!this._pill.visible) {
            this._pill.show();
            this._placeDefault();
        }
        if (paused !== this._pausedShown) {
            // Grace window after a press: the optimistic glyph
            // leads, the poll must not flip it back while the
            // app round-trip (about 500ms) is still in flight.
            const nowS = GLib.get_monotonic_time() / 1000000;
            const grace = this._lastPauseClickSec &&
                nowS - this._lastPauseClickSec < 0.7;
            if (!grace) {
                this._pausedShown = paused;
                this._setPauseGlyph(paused);
                this._setBarsPaused(paused);
            }
        }
        // Asymmetric stamina: attack instantly on a louder poll,
        // release at 0.82 per 100ms poll (one third in ~500ms).
        this._level = level >= this._level
            ? level
            : Math.max(level, this._level * 0.82);
        const t = fmtTime(secs);
        if (t !== this._timeShown) {
            this._timeShown = t;
            this._time.set_text(t);
        }
    }
}
