# m3te

`m3te` is an enchanted crystal storybook match-3 game written in `sx` for **iOS**, **Android**, **macOS**, and **web (wasm)**.

Game logic, rendering, input, UI, audio mixing, QOA decoding, and animation live in `sx`. The FFI surface calls system frameworks only:

- **iOS**: UIKit, Metal, QuartzCore, OpenGLES (via `uikit.sx`), AVFoundation, CoreFoundation, and CoreMotion
- **Android**: AAudio and JNI (with OpenGL ES 3)
- **macOS**: SDL3, Metal, and QuartzCore (or OpenGL with `M3TE_OPENGL=1`)
- **Web (wasm)**: SDL3, WebGL 2, and a small C bridge (`src/save/save_wasm.c`) for `localStorage`

Swap adjacent gems or tap special pieces to trigger Rockets, Bombs, Seekers, Disco Balls, and two-piece Mega Combos. Clear 15 calibrated levels across 5 biomes on a scrolling world map. The game saves unlocked levels, star ratings, high scores, and audio settings locally on device.

Put the `sx` compiler on `PATH`. Helper scripts in `scripts/` and `tools/regen_goldens.sh` also read `SX` (`export SX=/path/to/sx`). Run all commands from the repository root.

---

## Gate

Run these commands to verify the test suite and native target builds:

```bash
export PATH="$HOME/projects/sx/zig-out/bin:$PATH"
sx test
sx build main.sx
sx build --target ios-sim main.sx
sx build --target aarch64-linux-android26 main.sx
```

Logic tests live in `tests/*.test.sx` and run through `sx test`.

Web (wasm) build status:

- `sx build --target wasm main.sx` (wasm32) currently fails in upstream `sx` (`library/modules/ui/renderer.sx`) with an `i64` to `isize` cast error on `glBufferData`.
- `sx build --target wasm64-unknown-emscripten main.sx` passes `sx` compilation and requires Emscripten (`emcc`) on `PATH` to compile C sources and link.

---

## Build and run

### iOS Simulator

```bash
sx build --target ios-sim main.sx
udid=$(xcrun simctl list devices booted | grep -Eo '[0-9A-Fa-f-]{36}' | head -1)
xcrun simctl install "$udid" sx-out/ios/M3te.app
xcrun simctl launch --terminate-running-process "$udid" co.swipelab.m3te
sleep 2
xcrun simctl io "$udid" screenshot /tmp/m3te.png
```

Pass `$udid` explicitly when more than one simulator is booted. Wait 2 seconds after launch before taking a screenshot so the launch screen clears. For a physical iPhone, build and install with `scripts/install_iphone.sh`.

### Android (API 26+, AAudio)

```bash
sx build --target aarch64-linux-android26 main.sx
adb install -r sx-out/android/m3te.apk
adb shell monkey -p co.swipelab.m3te -c android.intent.category.LAUNCHER 1
adb exec-out screencap -p > /tmp/m3te_android.png
```

The `aarch64-linux-android26` target links `libaaudio`. Read audio cue logs with `adb logcat -d -s sx`.

### macOS

```bash
sx build main.sx
./sx-out/macos/M3te
```

Run the binary from the repository root so `assets/` resolves. Set `M3TE_OPENGL=1` to select OpenGL instead of Metal.

### Web (wasm)

```bash
sx build --target wasm64-unknown-emscripten main.sx
(cd sx-out/wasm64 && python3 -m http.server 8000)
```

Open `http://localhost:8000` in a browser. Browser autoplay pauses audio until the first tap. For 32-bit wasm (`sx build --target wasm main.sx`, output in `sx-out/wasm32`), see the upstream `renderer.sx` note in **Gate**.

---

## Architecture and view layer

`main.sx` initializes `UiRoot` and `UIRenderer` and routes pointer, scroll, and lifecycle events into the fluent view tree.

- **Fluent view layer** (`modules/ui/fluent`): Screens, crests, medallions, buttons, and overlays build as `View` trees.
- **Diegetic storybook chrome** (`src/views/candy.sx`): This module renders jewel medallions, gold bezels, parchment crests, Fraunces typography with gradient paints and contours, and elastic press springs.
- **World map** (`src/views/menu.sx`): This screen renders the scrolling 5-biome map, level nodes, unlock animations, level preview crests, and hanging crystal charms.
- **Pendulum physics** (`src/platform/gyro.sx`): This module reads CoreMotion gravity and rotation rate on iOS to swing the hanging map charms.
- **Board view** (`src/views/board_view.sx`): This screen renders the twilight velvet board, astrolabe special halos, icon-first crests, vector crystal FX (`BoardGridView`), score popups (`BoardPopupOverlay`), and the hardware-skinned 3D Glass Swift (`SwiftOverlayLayer`). Portrait mode draws a plucked golden score arch above the board, and landscape mode draws a vertical score thread.
- **App compositor** (`src/views/app_view.sx`): `AppSlide` animates the horizontal slide between `menu.sx` and `board_view.sx` with per-page clipping.

---

## Layout

| Path | Role |
|------|------|
| `main.sx` | Entry point, frame loop, GPU init, `UiRoot` and `UIRenderer` runtime, `M3TE_*` capture hooks |
| `build.sx` | Per-target build, framework, link flag, and asset bundle configuration |
| `src/game/` | Headless game model: board, combo pieces, 15 levels, bot calibrator, layout, animation, vector FX, 3D Glass Swift (`swift3d.sx`), session, swipe |
| `src/platform/gyro.sx` | iOS CoreMotion gravity and gyroscope reader plus damped pendulum physics |
| `src/views/candy.sx` | Diegetic storybook chrome, Fraunces typography, jewel medallions, parchment crests, and elastic press springs |
| `src/views/menu.sx` | Scrolling 5-biome world map, level preview modal, and hanging crystal charms |
| `src/views/board_view.sx` | Twilight velvet board, astrolabe special halos, plucked golden score arch, icon-first crests, vector FX, popups, and 3D Swift overlay |
| `src/views/app_view.sx` | Horizontal page slide compositor (`AppSlide`) between map and board |
| `src/audio/` | Pure-`sx` QOA decoder (`qoa.sx`), 23-cue G-major SFX bank, shared mixer, iOS AVFoundation / Android AAudio / SDL3 backends, and iOS haptics (`haptics.sx`) |
| `src/save/` | Atomic v2 local persistence (`stars[15]`, `level_best[15]`, `sfx_on`, `music_on`, `seen_tips`) for files and web `localStorage` (`save_wasm.c`) |
| `tests/` | Native `sx test` suite (`tests/*.test.sx` and `tests/helpers.sx`) |
| `scripts/` | Physical device install and App Store / Google Play release scripts (`install_iphone.sh`, `build_ipa.sh`, `build_aab.sh`, `version.py`, `release.py`) |
| `tools/` | Level calibrator (`calibrate_levels.sx`), WAV pitch checker (`measure_pitch.py`), and golden capture script (`regen_goldens.sh`, v1 visual baseline pending Milestone 2 refresh) |
| `goldens/` | Reference v1 screenshots for visual comparison (pending Milestone 2 refresh) |
| `icons/` | App icon source (`AppIcon.png`) |
| `store/` | App Store metadata, screenshots, and shared release notes |

---

## Capture hooks

Capture hooks are startup-only environment variables that do not alter normal play. When any capture hook is set, the app mutes audio and skips save writes.

On `simctl launch`, prefix each variable with `SIMCTL_CHILD_` and pass `--terminate-running-process` so a fresh process reads the values. On macOS, pass them in the shell environment (`M3TE_FX=11 ./sx-out/macos/M3te`).

| Variable | Effect |
|----------|--------|
| `M3TE_START_LEVEL=n` | Start directly on level `n` (`1..15`) instead of the world map |
| `M3TE_SHOW_COMBOS=1` | Place all 5 special pieces (horizontal Rocket, vertical Rocket, Bomb, Seeker, Disco Ball) on row 3 |
| `M3TE_DEMO_PROGRESS=n` | Seed in-memory demo progress for the first `n` levels (`0..15`) |
| `M3TE_MAP_FOCUS=n` | Focus the world map on level `n` (`1..15`) at startup |
| `M3TE_MAP_PREVIEW=n` | Focus level `n` (`1..15`) and open its level preview crest on the world map |
| `M3TE_ANIM_TIME=t` | Pin the animation clock at `t` seconds (`0` = rest) |
| `M3TE_TRANS=t` | Pin the menu-to-board slide transition at progress `t` (`0.0..1.0`) |
| `M3TE_SELECT=i` | Select cell index `i` (`row * 8 + col`) at `since = clock` |
| `M3TE_SELECT_LIVE=i` | Select cell index `i` with `since = clock - 1.0` to show steady-state selection |
| `M3TE_FX=n` | Commit the `n`-th legal swap and advance animation and FX to `M3TE_ANIM_TIME` |
| `M3TE_BADSWAP=n` | Commit the `n`-th illegal adjacent pair and advance rebound animation to `M3TE_ANIM_TIME` |
| `M3TE_TARGET=score` | Override the current board target score (`0` triggers a win state) |
| `M3TE_MOVE_LIMIT=n` | Override the current board move limit (`0` triggers a lose state) |
| `M3TE_RESTART=1` | Restart the board on seed `1337` after applying overrides |
| `M3TE_SCENE=id` | Launch a deterministic verification scene (`F1`, `F3`, `F3_L15`, `S1`–`S3`, `V1_L1`, `V1_L5`, `V2`, `V3_CROSS`, `V3_MEGA`, `V4`–`V9`, `B1`–`B5`, `B6_ROCKET`, `B6_BOMB`, `X1`) at `M3TE_ANIM_TIME` |
| `M3TE_ANNOTATE=1` | Draw ground-point, shadow, and altitude telemetry overlays on active 3D Swifts |
| `M3TE_FORCE_WIN=stars` | Show a completed win crest (`2` for 2 stars, any other nonzero value for 3 stars) with new-best state |
| `M3TE_FORCE_LOSE=1` | Show a completed lose crest at 82% of the 1-star score goal |
| `M3TE_FPS=1` | Show the corner FPS overlay (triggers capture mode: mutes audio and skips save writes) |

On debuggable Android builds, `SxApp.onCreate` also reads matching launch intent extras (`--es m3te_scene <id> --es m3te_time <t> --es m3te_annotate 1`). Release Android builds ignore these intent extras.

Two additional environment variables control runtime behavior without entering capture mode. `M3TE_OPENGL=1` selects OpenGL on macOS, and `M3TE_SAVE_DIR=<path>` overrides the local save directory.

Example capture of a resting board on iOS Simulator:

```bash
SIMCTL_CHILD_M3TE_ANIM_TIME=0 xcrun simctl launch --terminate-running-process \
  "$udid" co.swipelab.m3te
sleep 2 && xcrun simctl io "$udid" screenshot goldens/p6_idle_t0.png
```

Run `bash tools/regen_goldens.sh` on a booted simulator to regenerate the v1 visual baseline screenshot set (pending Milestone 2 refresh). Inspect iOS audio cue order with:

```bash
xcrun simctl spawn "$udid" log show --last 30s \
  --predicate 'eventMessage CONTAINS "[sx] audio"' --style compact
```

---

## Assets

- **Art**: Original hand-painted crystal sprites (`assets/gems/gems.png`, `assets/gems/specials.png`) and UI chrome atlas (`assets/ui/chrome.png`). Match shards, glints, blast rings, and filaments render procedurally as vector paths. Original map and icon art live in `assets/map/world_map.jpg` (5-biome map), `assets/map/world_map_blur.jpg` (board backdrop), and `icons/AppIcon.png`.
- **SFX**: 23 original warm G-major clips in `assets/audio/` (44100 Hz, mono, signed 16-bit PCM WAV). See `assets/audio/LICENSE.txt` for the full cue list and ownership. Measure clip pitch with `python3 tools/measure_pitch.py <file.wav>`.
- **Music**: `assets/audio/pastel-puzzle-time.qoa`. `src/audio/qoa.sx` decodes this 32 kHz mono QOA loop in pure `sx`. Toggle music and SFX with the hanging charms on the world map.
- **Font**: Fraunces static cuts (`assets/fonts/Fraunces_9pt_Soft-SemiBold.ttf` and `assets/fonts/Fraunces_72pt_Soft-Bold.ttf`), licensed under SIL OFL 1.1 (`assets/fonts/OFL.txt`).

---

## Conventions

- Write game code in `sx` and limit FFI to system frameworks.
- Keep capture hooks startup-only and environment-guarded.
- Compare goldens across the board and HUD region, not the device status bar.
