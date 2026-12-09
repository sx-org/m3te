#!/bin/bash
# Regenerate goldens via the deterministic capture hooks (see README capture
# table). Requires one BOOTED iPhone-class simulator.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

# Resolve sx: $SX, then PATH, then a sibling checkout ../sx/zig-out/bin/sx.
if [[ -z "${SX:-}" ]]; then
    if command -v sx >/dev/null 2>&1; then
        SX="$(command -v sx)"
    elif [[ -x "$ROOT_DIR/../sx/zig-out/bin/sx" ]]; then
        SX="$ROOT_DIR/../sx/zig-out/bin/sx"
    else
        echo "sx not found; set SX=/path/to/sx or put sx on PATH" >&2
        exit 2
    fi
elif [[ ! -x "$SX" ]]; then
    echo "sx binary not found/executable at: $SX" >&2
    exit 2
fi

UDID="$(xcrun simctl list devices booted | python3 -c 'import re,sys; m=re.search(r"[0-9A-Fa-f-]{36}", sys.stdin.read()); print(m.group(0) if m else "")')"
if [[ -z "$UDID" ]]; then
    echo "no booted simulator" >&2
    exit 2
fi

"$SX" build --target ios-sim main.sx
xcrun simctl install "$UDID" sx-out/ios/M3te.app

shot() {
    name="$1"; shift
    if [ $# -gt 0 ]; then
        env "$@" xcrun simctl launch --terminate-running-process "$UDID" co.swipelab.m3te >/dev/null || {
            echo "launch failed for golden: $name" >&2
            return 1
        }
    else
        xcrun simctl launch --terminate-running-process "$UDID" co.swipelab.m3te >/dev/null || {
            echo "launch failed for golden: $name" >&2
            return 1
        }
    fi
    sleep 2
    xcrun simctl io "$UDID" screenshot "goldens/$name.png" >/dev/null || {
        echo "screenshot failed for golden: $name" >&2
        return 1
    }
    printf '  %s\n' "$name"
}

shot p4_board            SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p4_hud              SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p9_polish           SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p5_swap_before      SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p6_idle_t0          SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p6_idle_mid         SIMCTL_CHILD_M3TE_ANIM_TIME=1.0
shot p6_select           SIMCTL_CHILD_M3TE_ANIM_TIME=0.17 SIMCTL_CHILD_M3TE_SELECT=27
shot p6_select_live      SIMCTL_CHILD_M3TE_ANIM_TIME=1.0 SIMCTL_CHILD_M3TE_SELECT_LIVE=27
shot p7_win              SIMCTL_CHILD_M3TE_TARGET=0 SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p7_lose             SIMCTL_CHILD_M3TE_MOVE_LIMIT=0 SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p7_restart          SIMCTL_CHILD_M3TE_TARGET=0 SIMCTL_CHILD_M3TE_RESTART=1 SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p6_fx_match         SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.22
shot p11_combo_deep      SIMCTL_CHILD_M3TE_FX=11 SIMCTL_CHILD_M3TE_ANIM_TIME=0.22
shot p16_swap            SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.10
shot p16_badswap         SIMCTL_CHILD_M3TE_BADSWAP=41 SIMCTL_CHILD_M3TE_ANIM_TIME=0.0576
shot p17_fall            SIMCTL_CHILD_M3TE_FX=11 SIMCTL_CHILD_M3TE_ANIM_TIME=1.51
shot p17_stagger         SIMCTL_CHILD_M3TE_FX=11 SIMCTL_CHILD_M3TE_ANIM_TIME=1.91
shot p17_land            SIMCTL_CHILD_M3TE_FX=11 SIMCTL_CHILD_M3TE_ANIM_TIME=1.94
shot p18_pop             SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.21
shot p18_stagger         SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.22
shot p20_fps             SIMCTL_CHILD_M3TE_FPS=1 SIMCTL_CHILD_M3TE_ANIM_TIME=0
shot p6_anim_swap        SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.08
shot p6_anim_clear       SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.23
shot p6_fx               SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.23
shot p6_inputlock_board  SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.23
shot p6_anim_fall        SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=0.41
shot p6_anim_after       SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=2.0
shot p5_swap_after       SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=2.0
shot p6_fx_after         SIMCTL_CHILD_M3TE_FX=3 SIMCTL_CHILD_M3TE_ANIM_TIME=2.0

shot menu
shot slide_mid           SIMCTL_CHILD_M3TE_TRANS=0.5

echo "done: $(ls goldens/*.png | wc -l) goldens"
