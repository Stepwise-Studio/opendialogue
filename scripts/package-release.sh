#!/bin/sh
# Assemble dist/opendialogue-<version>-linux-x86_64.tar.gz (+ .sha256).
set -eu

cd "$(dirname "$0")/.."
VERSION=$(sed -n 's/^version = "\([^"]*\)".*/\1/p' Cargo.toml | head -1)
NAME="opendialogue-$VERSION-linux-x86_64"
OUT="dist/$NAME"

echo "Building release binaries (version $VERSION) ..."
cargo build --release

rm -rf "$OUT"
mkdir -p "$OUT/capsule/icons" "$OUT/packaging"
cp target/release/opendialogue target/release/opendialogue-watcher "$OUT/"
cp capsule/extension.js capsule/metadata.json "$OUT/capsule/"
cp capsule/icons/*.svg "$OUT/capsule/icons/"
cp packaging/install.sh packaging/opendialogue.desktop packaging/opendialogue-watcher.desktop packaging/opendialogue.svg "$OUT/packaging/"
cp packaging/install.sh "$OUT/install.sh"
cp README.md LICENSE "$OUT/"
chmod +x "$OUT/opendialogue" "$OUT/opendialogue-watcher" "$OUT/install.sh"
if command -v strip >/dev/null 2>&1; then
    strip "$OUT/opendialogue" "$OUT/opendialogue-watcher" || true
fi

tar -czf "dist/$NAME.tar.gz" -C dist "$NAME"
(cd dist && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
echo "Wrote dist/$NAME.tar.gz"
sha256sum "dist/$NAME.tar.gz"
du -h "dist/$NAME.tar.gz"
