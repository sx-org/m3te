#!/usr/bin/env bash
# preLaunchTask for "Debug M3te (iOS sim)": build M3te for the iOS simulator
# with debug info, install it on a booted simulator, and launch it paused for
# lldb (--wait-for-debugger).
set -euo pipefail

SX="${SX:-$(command -v sx || true)}"
if [ -z "$SX" ] || [ ! -x "$SX" ]; then
  echo "sx binary not found. Set SX or put sx on PATH." >&2
  exit 1
fi

DSYMUTIL="${DSYMUTIL:-$(command -v dsymutil || true)}"
if [ -z "$DSYMUTIL" ] || [ ! -x "$DSYMUTIL" ]; then
  echo "dsymutil not found on PATH." >&2
  exit 1
fi

SIM="${SIM_UDID:-$(xcrun simctl list devices booted | python3 -c 'import re,sys; m=re.search(r"[0-9A-Fa-f-]{36}", sys.stdin.read()); print(m.group(0) if m else "")')}"
if [ -z "$SIM" ]; then
  echo "No booted iOS simulator found. Boot a simulator or set SIM_UDID." >&2
  exit 1
fi

APP="sx-out/ios/M3te.app"
BUNDLE="co.swipelab.m3te"

# Debug build: -O0 + DWARF (--emit-obj keeps the object), then a portable .dSYM.
"$SX" build --target ios-sim --emit-obj main.sx
"$DSYMUTIL" "$APP/M3te"

open -a Simulator
xcrun simctl install "$SIM" "$APP"
xcrun simctl terminate "$SIM" "$BUNDLE" >/dev/null 2>&1 || true

# Launch paused; the app waits at its entry until lldb attaches and continues.
xcrun simctl launch --wait-for-debugger "$SIM" "$BUNDLE"
