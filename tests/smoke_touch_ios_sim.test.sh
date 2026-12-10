#!/usr/bin/env bash
# Runs scripts/smoke_touch_ios_sim.sh against stub xcrun and xcodebuild and
# checks the simulator commands it runs after xcodebuild exits.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
udid="11111111-2222-3333-4444-555555555555"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/scripts" "$work/sx-out/ios/M3te.app" "$work/bin" "$work/tmp"
cp "$root/scripts/smoke_touch_ios_sim.sh" "$work/scripts/"

cat > "$work/bin/xcrun" <<'SH'
#!/usr/bin/env bash
echo "xcrun $*" >> "$STUB_LOG"
if [ "$*" = "simctl list devices -j" ]; then
  printf '{"devices": {"com.apple.CoreSimulator.SimRuntime.iOS-26-5": [{"name": "iPhone 17", "udid": "%s", "state": "%s", "isAvailable": true}]}}\n' \
    "$STUB_UDID" "$STUB_SIM_STATE"
fi
SH
cat > "$work/bin/xcodebuild" <<'SH'
#!/usr/bin/env bash
echo "xcodebuild" >> "$STUB_LOG"
exit "$STUB_XCODEBUILD_STATUS"
SH
chmod +x "$work/bin/xcrun" "$work/bin/xcodebuild"

failures=0

# expect_exit <name> <simulator state> <xcodebuild status> <expected status> <expected commands after xcodebuild>
expect_exit() {
  local name="$1" sim_state="$2" xcodebuild_status="$3" want_status="$4" want_after="$5"
  : > "$work/log"
  local status=0
  STUB_LOG="$work/log" STUB_UDID="$udid" STUB_SIM_STATE="$sim_state" STUB_XCODEBUILD_STATUS="$xcodebuild_status" \
    PATH="$work/bin:$PATH" TMPDIR="$work/tmp" \
    bash "$work/scripts/smoke_touch_ios_sim.sh" --no-build > "$work/out" 2>&1 || status=$?
  local after
  after="$(sed '1,/^xcodebuild$/d' "$work/log")"
  if [ "$status" -ne "$want_status" ] || [ "$after" != "$want_after" ]; then
    echo "FAIL: $name" >&2
    echo "  exit status $status, want $want_status" >&2
    printf '  after xcodebuild:\n%s\n  want:\n%s\n' "$after" "$want_after" >&2
    sed 's/^/  | /' "$work/out" >&2
    failures=$((failures + 1))
  else
    echo "ok: $name"
  fi
}

expect_exit "a failed run on a booted simulator stops the app and keeps the xcodebuild status" \
  Booted 65 65 \
  "xcrun simctl terminate $udid co.swipelab.m3te"

expect_exit "a passed run on a simulator the script booted stops the app and shuts the simulator down" \
  Shutdown 0 0 \
  "xcrun simctl terminate $udid co.swipelab.m3te
xcrun simctl shutdown $udid"

[ "$failures" -eq 0 ]
