#!/usr/bin/env bash
# Builds the Linux app (debug, no bundle) — the Linux twin of build-debug.cmd.
# Light by default (2 jobs, no debug info) so it does not starve a running model;
# CARGO_BUILD_JOBS=0 ./build-linux.sh builds at full speed.
# Needs: Rust (~/.cargo/bin), Node (on PATH or in ~/.local/node-*), WebKitGTK 4.1 dev packages.
set -euo pipefail
cd "$(dirname "$0")"

export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v node >/dev/null; then
  NODE_DIR="$(ls -d "$HOME"/.local/node-v*-linux-x64 2>/dev/null | sort -V | tail -1 || true)"
  [ -n "$NODE_DIR" ] && export PATH="$NODE_DIR/bin:$PATH"
fi
command -v node >/dev/null || { echo "Node.js not found"; exit 1; }
command -v cargo >/dev/null || { echo "Rust (cargo) not found"; exit 1; }

export CARGO_PROFILE_DEV_DEBUG=0
if [ "${CARGO_BUILD_JOBS:-}" = "0" ]; then unset CARGO_BUILD_JOBS; else export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-2}"; fi

[ -d node_modules ] || npm ci --no-audit --no-fund
BUILD_ROOT="${QUINTESSENTIA_BUILD_ROOT:-..}"
[ -f "$BUILD_ROOT/installer/build_payload.py" ] || { echo "Set QUINTESSENTIA_BUILD_ROOT to the engine source tree"; exit 1; }
python3 "$BUILD_ROOT/installer/build_payload.py" --target linux --output "$PWD/src-tauri/bootstrap"
npm run tauri build -- --debug --no-bundle
echo "Built: $(pwd)/src-tauri/target/debug/quintessentia-desktop"
