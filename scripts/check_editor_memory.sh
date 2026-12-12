#!/usr/bin/env bash
# Run after sx build main.sx on macOS.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p .sx-tmp
run=$(mktemp -d .sx-tmp/editor-memory.XXXXXXXX)
log="$run/leaks.log"
echo "Allocation report in $log"

# leaks exits with 1 when it finds any leak, including framework allocations.
status=0
M3TE_SAVE_DIR="$PWD/$run" M3TE_BENCH=map_active M3TE_EDITOR=1 MallocStackLogging=1 \
    leaks --quiet --atExit -- ./sx-out/macos/M3te >"$log" 2>&1 || status=$?
if ((status > 1)) || ! grep -F '[BENCH] mode=map_active' "$log" || ! grep 'leaks for' "$log"; then
    head -20 "$log" >&2
    exit 1
fi
if grep -m 1 -E 'sx\.(RenderTree\.|RenderContext\.add|editor_other_screen )' "$log"; then
    echo "The editor retained drawing data after shutdown." >&2
    exit 1
fi
