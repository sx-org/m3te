#!/usr/bin/env bash
# Run after sx build main.sx on macOS.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .sx-tmp
run=$(mktemp -d .sx-tmp/memory.XXXXXXXX)
echo "Allocation reports in $run"

check_scene_memory() {
    local scene="$1" mode="$2" editor="$3" status=0
    local log="$run/$scene.log"
    echo "Checking $scene"

    # leaks exits with 1 for system cycles, even if the app owns no leaked blocks.
    M3TE_SAVE_DIR="$PWD/$run" M3TE_BENCH="$mode" M3TE_EDITOR="$editor" MallocStackLogging=1 \
        leaks --quiet --atExit -- ./sx-out/macos/M3te >"$log" 2>&1 || status=$?
    if ((status > 1)) || ! grep -F "[BENCH] mode=$mode" "$log" || ! grep 'leaks for' "$log"; then
        head -20 "$log" >&2
        exit 1
    fi
    if grep -m 1 -E '^[[:space:]]*[0-9]+[[:space:]]+M3te[[:space:]]+0x' "$log"; then
        echo "A leaked allocation has a game frame in its stack." >&2
        exit 1
    fi
}

check_scene_memory map map_active 0
check_scene_memory board board_plain 0
check_scene_memory editor map_active 1
