# OpenDialogue

Local-first meeting transcription for Linux. Rust + GPUI. Everything on-device — nothing leaves this machine.

OpenDialogue records your microphone and the system audio (everyone else on the call) as two channels, transcribes them on-device with speaker diarization, and keeps a searchable library of meetings on disk. Mark highlights while you listen back, rename speakers, crop profile photos, export Markdown. A small GNOME capsule pill floats over your desktop while recording: live waveform, timer, pause, stop.

## Features

- **Two-channel capture** — mic and system audio via PipeWire, no virtual cables, no bots joining your meetings.
- **On-device diarized transcription** — Parakeet TDT int8 (CPU) by default, Whisper fallback, Nemotron-3 diarization labels other participants by voice.
- **Fully offline after install** — models download once (~1 GB), then the app never touches the network.
- **Recording capsule** — GNOME Shell extension pill with a live waveform that follows your voice.
- **Meeting watcher** — detects when a meeting app starts capturing audio and offers one-click transcription; binds a global shortcut (default Super+M style, configurable) to toggle recording.
- **Library** — SQLite store, fast search, rename/title editing, speaker names and avatars, highlights, Markdown export.
- **Quiet chrome** — zinc-on-black interface, true-black backgrounds, no accent-color confetti.

## Install (release tarball)

Requirements: a Linux desktop with PipeWire (`pw-record`, `wpctl`). The capsule pill needs GNOME Shell 50; the app itself runs on any desktop.

```bash
tar xzf opendialogue-v0.1.0-linux-x86_64.tar.gz
cd opendialogue-v0.1.0-linux-x86_64
./install.sh            # add --with-whisper for the optional Whisper fallback model
```

`install.sh` installs the binaries to `~/.local/bin`, the capsule extension, desktop entries and watcher autostart, and downloads the models (checksum-verified) into `~/.local/share/opendialogue/models/`. After installing, **log out and back in once** so GNOME Shell loads the capsule extension, then launch `opendialogue` from your app grid or a terminal.

Useful flags: `./install.sh --skip-models`, `./install.sh --models-only`, `./install.sh --prefix /usr/local` (then run with sudo where needed).

## Build from source

```bash
cargo build --release
cargo test --release
./target/release/opendialogue
```

Models are looked up in `${XDG_DATA_HOME:-~/.local/share}/opendialogue/models/`. If they are missing, the app still opens — recording stays disabled until a transcription model is present. Point the `OPENDIALOGUE_*` env vars (below) anywhere to override locations.

| Env var | Purpose |
|---|---|
| `OPENDIALOGUE_ENGINE=parakeet\|whisper` | Force a transcription engine |
| `OPENDIALOGUE_PARAKEET_MODEL` | Parakeet model directory |
| `OPENDIALOGUE_UNIFIED_MODEL` | Streaming Parakeet Unified directory |
| `OPENDIALOGUE_WHISPER_MODEL` | Whisper `.bin` model path |
| `OPENDIALOGUE_DIAR_MODEL` | Diarization ONNX path |
| `OPENDIALOGUE_DIARIZATION=0` | Disable diarization |
| `OPENDIALOGUE_STREAMING=0` | Disable streaming transcription |
| `OPENDIALOGUE_SILERO_VAD` | Silero VAD ONNX path |
| `OPENDIALOGUE_VAD=energy` | Use the energy VAD instead of Silero |

Legacy `NEVERLAND_*` names still work. Upgrading from Neverland Meetings builds: the data directory is migrated automatically on first launch.

## How it works

- `src/audio.rs` — PipeWire capture (mic + system), Silero/energy VAD, chunking.
- `src/transcribe.rs` — Parakeet/Whisper engines, Nemotron diarizer.
- `src/store.rs` — SQLite library, data-dir resolution with legacy migration.
- `src/main.rs` — the GPUI interface, capsule-state publisher, shortcut management.
- `src/bin/opendialogue-watcher.rs` — meeting detection, start prompt, GNOME keybinding sync.
- `capsule/` — the GNOME Shell capsule extension (waveform pill).
- `packaging/` — installer, desktop entries, icon. `scripts/package-release.sh` assembles a release tarball.

Measured numbers live in [docs/benchmarks.md](docs/benchmarks.md). The website with screenshots is in [docs/index.html](docs/index.html).

## Privacy

OpenDialogue has no accounts, no telemetry, and no network calls in the app itself. Audio is transcribed on your CPU/GPU and stored only in your data directory (`~/.local/share/opendialogue/`). The installer downloads models once from their public hosts; after that you can disconnect and use it forever.

## Models and licenses

Models are fetched by `install.sh` from their public hosts and remain under their own licenses (upstream model cards apply): Parakeet TDT int8 (NVIDIA Parakeet), Nemotron-3 Diarization ONNX (NVIDIA, via the parakeet-rs model zoo), Silero VAD (MIT, via sherpa-onnx), and optionally whisper.cpp large-v3-turbo (MIT). The OpenDialogue code itself is MIT — see [LICENSE](LICENSE).

## Status

Linux/GNOME today. The capture layer is PipeWire-specific; macOS and Windows ports would need new capture backends (CoreAudio/WASAPI) behind `src/audio.rs`. Contributions welcome.
