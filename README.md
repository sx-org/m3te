# m3te

A candy match-3 game written **entirely in sx**, running on **iOS**, **Android**,
**macOS**, and **web (wasm)**. Game logic, rendering, input, UI, audio wiring,
and animation are all sx; the only non-sx surface is FFI to system frameworks
(UIKit/Metal/AudioToolbox on iOS, AAudio on Android, SDL3 on macOS/wasm).

Play: swipe adjacent gems, clear matches, cascade for combos, beat the score
goal before moves run out. Ten hand-tuned levels with unlock progression and
a best-run high score.

Requires the **sx** compiler on `PATH`, or set `SX` to the binary
(e.g. `export SX=/path/to/sx`). Run everything from the **repo root**.

---

## Gate

Both halves must pass:

```bash
sx build --target ios-sim main.sx
bash tools/run_tests.sh
```

Logic tests: any `tests/<name>.sx` with a `tests/expected/<name>.exit` marker.
Regenerate after intentional changes: `bash tools/run_tests.sh --update`.

---

## Build & run

### iOS Simulator

```bash
sx build --target ios-sim main.sx
udid=$(xcrun simctl list devices booted | grep -Eo '[0-9A-Fa-f-]{36}' | head -1)
xcrun simctl install "$udid" sx-out/ios/M3te.app
xcrun simctl launch --terminate-running-process "$udid" co.swipelab.m3te
sleep 2
xcrun simctl io "$udid" screenshot /tmp/m3te.png
```

If more than one simulator is **Booted**, pass `$udid` explicitly (`booted` is
ambiguous). Always wait ~2s after launch before screenshotting, or you capture
the white launch screen. Goldens compare the board + HUD, not the status bar.

### Android (API 26+ — AAudio)

```bash
sx build --target aarch64-linux-android26 main.sx
adb install -r sx-out/android/m3te.apk
adb shell monkey -p co.swipelab.m3te -c android.intent.category.LAUNCHER 1
adb exec-out screencap -p > /tmp/m3te_android.png
```

Plain `--target android` expands to API 21 and cannot link `libaaudio`. Cue
logs: `adb logcat -d -s sx`.

### macOS

```bash
sx build main.sx
./sx-out/macos/M3te          # run from repo root so assets/ resolves
```

### Web (wasm)

```bash
sx build --target wasm main.sx
(cd sx-out/wasm32 && python3 -m http.server 8000)   # open localhost:8000
```

Audio starts suspended (browser autoplay) and resumes on the first tap.

---

## Layout

| Path | Role |
|------|------|
| `main.sx` | Entry, frame loop, GPU setup, `M3TE_*` capture hooks |
| `build.sx` | Per-target build / bundle config |
| `src/game/` | Headless model: board, layout, anim, FX, levels, session, swipe |
| `src/views/` | Menu, board view, app compositor (menu↔game slide) |
| `src/audio/` | SFX + BGM mixer; iOS / AAudio / SDL backends |
| `src/save/` | `{unlocked, best, sfx, music}` — file / localStorage |
| `tests/` | Pure-sx snapshots (`tools/run_tests.sh`) |
| `goldens/` | Reference screenshots (not pixel-exact) |
| `tools/regen_goldens.sh` | Regenerate all goldens via capture hooks (needs a booted sim) |

---

## Capture hooks

Startup-only env vars (normal play is untouched). On `simctl launch`, prefix
with `SIMCTL_CHILD_` and pass `--terminate-running-process` so a fresh process
re-reads the pins.

| var | effect |
|-----|--------|
| `M3TE_ANIM_TIME=t` | Freeze animation clock at phase `t` (`0` = rest) |
| `M3TE_SELECT=i` | Force-select cell `i` (`row*8+col`) |
| `M3TE_FX=n` | Commit n-th legal swap + FX/audio (`3` = single match, `11` = depth-5 cascade on seed 1337) |
| `M3TE_BADSWAP=n` | Commit n-th illegal adjacent pair → bounce-back (`41` on seed 1337) |
| `M3TE_TARGET=0` | Force level won |
| `M3TE_MOVE_LIMIT=0` | Force level lost |
| `M3TE_RESTART=1` | Restart board after overrides |
| `M3TE_FPS=1` | Show corner FPS overlay |

Example (resting board golden):

```bash
SIMCTL_CHILD_M3TE_ANIM_TIME=0 xcrun simctl launch --terminate-running-process \
  "$udid" co.swipelab.m3te
sleep 2 && xcrun simctl io "$udid" screenshot goldens/p6_idle_t0.png
```

Full scenario list: `bash tools/regen_goldens.sh`. Cue order on device:

```bash
xcrun simctl spawn "$udid" log show --last 30s \
  --predicate 'eventMessage CONTAINS "[sx] audio"' --style compact
```

On macOS, pass hooks in the shell env (`M3TE_FX=11 ./sx-out/macos/M3te`).

---

## Assets

- **SFX** — curated Triple Treat pack clips (not synthesized): mono WAV
  44100/Int16. Provenance per cue in `assets/audio/LICENSE.txt`. Read-only
  pitch check: `tools/measure_pitch.py`. Do not regenerate with a synth script.
- **Music** — `assets/audio/music.wav` (CC0 “Happy” by Alex McCulloch). Toggle
  on the main menu with SFX.
- **Art** — candy gems / background under `assets/`. After art changes, refresh
  affected goldens via `tools/regen_goldens.sh`.

---

## Conventions

- Everything in sx; FFI only for system frameworks.
- Capture hooks are startup-only and env-guarded.
- Goldens are visual references — compare board + HUD, not the status strip.
