#!/bin/sh
# OpenDialogue installer: binaries + GNOME capsule + desktop entries + models.
# Models download once (checksum-verified); afterwards the app is fully offline.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PREFIX="$HOME/.local"
SKIP_MODELS=0
MODELS_ONLY=0
WITH_WHISPER=0

for arg in "$@"; do
    case "$arg" in
        --skip-models) SKIP_MODELS=1 ;;
        --models-only) MODELS_ONLY=1 ;;
        --with-whisper) WITH_WHISPER=1 ;;
        --prefix=*) PREFIX=${arg#--prefix=} ;;
        -h|--help)
            echo "Usage: ./install.sh [--prefix DIR] [--skip-models] [--models-only] [--with-whisper]"
            exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

BIN_DIR="$PREFIX/bin"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/opendialogue"
EXT_DIR="$HOME/.local/share/gnome-shell/extensions/opendialogue-capsule@opendialogue"
APPS_DIR="$PREFIX/share/applications"
ICON_DIR="$PREFIX/share/icons/hicolor/scalable/apps"
AUTOSTART_DIR="$HOME/.config/autostart"
MODELS_DIR="$DATA_DIR/models"

sha_ok() { # file expected_sha
    [ -n "$2" ] || return 0
    printf '%s  %s\n' "$2" "$1" | sha256sum -c - >/dev/null 2>&1
}

download() { # url dest sha256-or-empty label
    url=$1 dest=$2 sha=$3 label=$4
    mkdir -p "$(dirname "$dest")"
    if [ -f "$dest" ] && sha_ok "$dest" "$sha"; then
        echo "  ok (cached): $label"
        return 0
    fi
    echo "  downloading: $label"
    tmp="$dest.tmp.$$"
    curl -fL --progress-bar -C - -o "$tmp" "$url" || curl -fL --progress-bar -o "$tmp" "$url"
    if [ -n "$sha" ] && ! sha_ok "$tmp" "$sha"; then
        echo "error: checksum mismatch for $label ($dest)" >&2
        rm -f "$tmp"
        exit 1
    fi
    mv "$tmp" "$dest"
    echo "  installed: $label"
}

install_files() {
    echo "Installing OpenDialogue to $PREFIX ..."
    fresh_capsule=0
    [ -f "$EXT_DIR/metadata.json" ] || fresh_capsule=1
    mkdir -p "$BIN_DIR" "$APPS_DIR" "$ICON_DIR" "$AUTOSTART_DIR" "$EXT_DIR"
    cp "$HERE/opendialogue" "$BIN_DIR/opendialogue"
    cp "$HERE/opendialogue-watcher" "$BIN_DIR/opendialogue-watcher"
    chmod +x "$BIN_DIR/opendialogue" "$BIN_DIR/opendialogue-watcher"

    cp "$HERE/capsule/extension.js" "$HERE/capsule/metadata.json" "$EXT_DIR/"
    mkdir -p "$EXT_DIR/icons"
    cp "$HERE/capsule/icons/"*.svg "$EXT_DIR/icons/"
    cp "$HERE/packaging/opendialogue.svg" "$ICON_DIR/opendialogue.svg"
    sed "s|__BIN__|$BIN_DIR|g" "$HERE/packaging/opendialogue.desktop" > "$APPS_DIR/opendialogue.desktop"
    sed "s|__BIN__|$BIN_DIR|g" "$HERE/packaging/opendialogue-watcher.desktop" > "$AUTOSTART_DIR/opendialogue-watcher.desktop"

    echo "  binaries:  $BIN_DIR/opendialogue (+ watcher)"
    if [ "$fresh_capsule" = 1 ] && command -v gnome-extensions >/dev/null 2>&1; then
        gnome-extensions enable opendialogue-capsule@opendialogue 2>/dev/null || echo "  After login, enable OpenDialogue Capsule in GNOME Extensions."
    fi
    echo "  capsule:   $EXT_DIR"
    echo "  launcher:  $APPS_DIR/opendialogue.desktop"
}

install_models() {
    echo "Installing models to $MODELS_DIR (~1 GB, one time only) ..."
    local_p="$MODELS_DIR/parakeet-tdt-0.6b-v3-int8"
    pk="https://huggingface.co/smcleod/parakeet-tdt-0.6b-v3-int8/resolve/main"
    download "$pk/encoder-model.int8.onnx" "$local_p/encoder-model.int8.onnx" \
        "6139d2fa7e1b086097b277c7149725edbab89cc7c7ae64b23c741be4055aff09" "Parakeet TDT encoder (int8)"
    download "$pk/decoder_joint-model.int8.onnx" "$local_p/decoder_joint-model.int8.onnx" \
        "eea7483ee3d1a30375daedc8ed83e3960c91b098812127a0d99d1c8977667a70" "Parakeet TDT decoder (int8)"
    download "$pk/vocab.txt" "$local_p/vocab.txt" \
        "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d" "Parakeet vocabulary"
    download "https://huggingface.co/altunenes/parakeet-rs/resolve/main/nemotron-3-diarization/nemotron3_diar_v3.onnx" \
        "$MODELS_DIR/nemotron3_diar_v3.onnx" \
        "c32d6056f1ca52bdd50a74e1e7c66d91e5147bc29f19ffa4c39cbe5452397d15" "Nemotron diarization"
    download "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx" \
        "$MODELS_DIR/silero_vad.onnx" \
        "7ed98ddbad84ccac4cd0aeb3099049280713df825c610a8ed34543318f1b2c49" "Silero VAD"
    if [ "$WITH_WHISPER" = 1 ]; then
        download "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin" \
            "$MODELS_DIR/ggml-large-v3-turbo.bin" "" "Whisper large-v3-turbo (optional fallback, 1.6 GB)"
    fi
}

check_deps() {
    missing=""
    for c in curl pw-record wpctl; do
        command -v "$c" >/dev/null 2>&1 || missing="$missing $c"
    done
    if [ -n "$missing" ]; then
        echo "warning: missing tools:$missing" >&2
        echo "  OpenDialogue needs PipeWire (pw-record, wpctl) for audio capture." >&2
    fi
    if ! command -v gnome-shell >/dev/null 2>&1; then
        echo "warning: GNOME Shell not found; the capsule pill will not load (app still runs)." >&2
    fi
}

# Standalone mode (curl .../install.sh | sh): no binaries next to this script,
# so fetch the latest release tarball, extract it, and re-run its installer.
if [ "$MODELS_ONLY" = 0 ] && { [ ! -x "$HERE/opendialogue" ] || [ ! -x "$HERE/opendialogue-watcher" ]; }; then
    ASSET_URL=$(curl -fsSL "https://api.github.com/repos/Stepwise-Studio/opendialogue/releases/latest" \
        | sed -n 's/.*"browser_download_url": *"\(https:[^"]*\.tar\.gz\)".*/\1/p' | head -n 1)
    [ -n "$ASSET_URL" ] || ASSET_URL="https://github.com/Stepwise-Studio/opendialogue/releases/download/v0.1.3/opendialogue-0.1.3-linux-x86_64.tar.gz"
    TMPDIR_OD=$(mktemp -d)
    echo "Downloading OpenDialogue to a temporary folder ..."
    curl -fL --progress-bar -o "$TMPDIR_OD/release.tar.gz" "$ASSET_URL"
    tar xzf "$TMPDIR_OD/release.tar.gz" -C "$TMPDIR_OD"
    EXTRACTED=$(find "$TMPDIR_OD" -mindepth 2 -maxdepth 2 -name install.sh | head -n 1)
    [ -n "$EXTRACTED" ] || { echo "error: could not find install.sh in the downloaded release." >&2; rm -rf "$TMPDIR_OD"; exit 1; }
    status=0
    "$EXTRACTED" "$@" || status=$?
    rm -rf "$TMPDIR_OD"
    exit "$status"
fi

if [ "$MODELS_ONLY" = 1 ]; then
    install_models
else
    [ -x "$HERE/opendialogue" ] && [ -x "$HERE/opendialogue-watcher" ] || {
        echo "error: opendialogue binaries not found next to install.sh (expected $HERE)." >&2
        echo "  Download the full release tarball, or build with: cargo build --release" >&2
        exit 1
    }
    install_files
    [ "$SKIP_MODELS" = 1 ] || install_models
fi
check_deps

cat <<EOF

Done. To finish:
  1. Log out and back in once (loads the GNOME capsule extension).
  2. Launch OpenDialogue from your app grid, or run: $BIN_DIR/opendialogue

The watcher starts automatically at login: it watches for meeting audio,
offers one-click start, and keeps the recording shortcut in sync.
All data and models live in $DATA_DIR — delete it to uninstall cleanly
(disable the capsule in GNOME Extensions / Tweaks first if you re-login).
EOF

