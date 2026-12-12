<p align="center">
  <img src="packaging/opendialogue.svg" width="96" alt="OpenDialogue icon">
</p>

<h1 align="center">OpenDialogue</h1>

<p align="center">
  Meetings, transcribed on your machine.<br>
  No cloud. No accounts. Nothing leaves your computer.
</p>

<p align="center">
  <a href="https://github.com/Stepwise-Studio/opendialogue/releases/latest"><img src="https://img.shields.io/github/v/release/Stepwise-Studio/opendialogue?label=Download" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"></a>
  <a href="https://opendialogue.stepwise.studio"><img src="https://img.shields.io/badge/Website-opendialogue.stepwise.studio-blue" alt="Website"></a>
</p>

![OpenDialogue main window](docs/shots/mainpage.jpg)

Press **Super+M** in any app and recording starts. A small floating pill shows
the timer while you work. Every voice is labelled as it speaks, and the whole
transcript is made and stored on your own computer.

## Features

- **Start from anywhere** — one shortcut, recording begins instantly.
- **Every voice gets detected** — speakers are labelled by voice on-device, and you can rename them in one click.
- **Mark the lines that matter** — highlight, bold and italic parts of the transcript; your marks stay in the export.
- **Export in one click** — clean Markdown with speakers, timestamps and highlights preserved.
- **Fully offline** — models download once during install. After that, no network, ever.

![Transcript with speakers and highlights](docs/shots/transcript.png)

## Install

Linux with PipeWire is all you need. One command installs the app and
downloads the speech models (about 1 GB, checksum-verified):

```bash
curl -fsSL https://raw.githubusercontent.com/Stepwise-Studio/opendialogue/main/packaging/install.sh | sh
```

After installing, log out and back in once so GNOME loads the floating
recording pill, then launch OpenDialogue from your app grid. The download
itself is about 29 MB.

Prefer a manual install, a release tarball, or building from source? See the
[releases page](https://github.com/Stepwise-Studio/opendialogue/releases/latest).

## Privacy

Transcription runs on your own CPU. Recordings live in one folder on your
disk (`~/.local/share/opendialogue/`). There is no account, no telemetry, and
the app makes no network calls — and it is open source, so you can check that
yourself.

## Models and licenses

Models are fetched by the installer from their public hosts under their own
licenses: Parakeet TDT int8 and Nemotron-3 diarization (NVIDIA), Silero VAD
(MIT, via sherpa-onnx), and optionally Whisper large-v3-turbo (MIT).
OpenDialogue itself is MIT licensed — see [LICENSE](LICENSE).

## Status

Linux today. macOS and Windows would need new audio capture backends.
Contributions welcome.

---

Built by [Stepwise Studio](https://github.com/Stepwise-Studio) · [Website](https://opendialogue.stepwise.studio)
