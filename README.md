# m3te

`m3te` is an enchanted crystal storybook match-3 game written in `sx` for **iOS**, **Android**, **macOS**, and **web (wasm)**.

Game logic, rendering, input, UI, audio mixing (the `sx` std mixer), music streaming, and animation live in `sx`. The FFI surface calls system frameworks only:

- **iOS**: UIKit, Metal, QuartzCore, OpenGLES (via `uikit.sx`), AVFoundation, CoreFoundation, and CoreMotion
- **Android**: AAudio and JNI (with OpenGL ES 3)
- **macOS**: SDL3, Metal, and QuartzCore (or OpenGL with `M3TE_OPENGL=1`)
- **Web (wasm)**: SDL3, WebGL 2, and a small C bridge (`src/save/save_wasm.c`) for `localStorage`

Swap adjacent gems or tap special pieces to trigger Rockets, Bombs, Seekers, Disco Balls, and two-piece Mega Combos. Use drag-hold or tap-preview on adjacent normal gems at 3 or more moves remaining to make a 2-move tactical non-matching swap. Wordless diegetic light-and-focus overlays guide first-time play across the map, swaps, specials, and tactical moves. Clear 26 calibrated river stones across 5 stages of a scrolling 6-stage world map, one Fur Elise phrase per stone, then defeat the Guardian at the Shrine to open the Stars sanctuary. The game saves unlocked levels, star ratings, high scores, seen guidance flags, and audio settings locally on the device.

Use an SX build with the [renderer and GPU cleanup APIs](https://git.swipelab.com/sx/sx/pulls/563). Put the `sx` compiler on `PATH`. Helper scripts in `scripts/` and `tools/regen_goldens.sh` also read `SX` (`export SX=/path/to/sx`). Run all commands from the repository root.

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

After a macOS build, run `scripts/check_memory.sh` to check the map, board and editor with Apple’s `leaks` tool. Each scene runs for 600 benchmark frames. The check fails if a leaked allocation has a game frame in its stack. The reports in `.sx-tmp/` also show system allocations.

Web (wasm) build status:

- `sx build --target wasm main.sx` (wasm32) currently fails in upstream `sx` (`library/modules/ui/renderer.sx`) with an `i64` to `isize` cast error on `glBufferData`.
- `sx build --target wasm64-unknown-emscripten main.sx` passes `sx` compilation and requires Emscripten (`emcc`) on `PATH` to compile C sources and link.

---

## Live editor

Run these commands from the repository root to open the desktop editor on macOS.

```bash
sx build main.sx
M3TE_EDITOR=1 ./sx-out/macos/M3te
```

The live map fills the window for one second. The camera pulls back to reveal the 16-inch MacBook Pro, which transforms into a landscape iPad and then an open landscape iPhone Duo. The Duo turns to portrait and folds shut. Its cover becomes the MacBook display, and the editor controls slide in. The sequence plays once.

Click or press **Space** to skip to the MacBook. Reduce Motion opens there immediately. During play, press **Tab** on the world map or drag the sound effects globe horizontally to the opposite edge, then pull down and release to open the editor.

### Device preview

Use the default macOS Metal renderer for the 3D preview. In **Device**, move the pointer over a model to see its full name and screen size in points. Click a model to reshape the device around the live game. Select an orientation to turn the device. The live scene rotates into the new viewport without a fade. The globe mounts follow the rim. With Reduce Motion on, both changes take effect immediately. Drag outside the screen to change the view. Drag a globe to test its cord. Switch to **Design** to move objects on the glass. The device settings apply to both the map and the board. OpenGL supports the flat design view.

Press **Space** or click the panel icon beside the screen size to hide or show the controls. The game keeps running. The wide preview keeps a slider below the device when there is room. It adjusts the hinge on a foldable, the lid on a laptop or the elevation on other devices. In **Device** or with the panel hidden, use **Left** and **Right** for 1° steps. Hold **Shift** for 10° steps.

On the map, pinch the trackpad to zoom around the pointer or scroll with two fingers to pan. In **Device**, press a river string, pull it to the first tension notch and release it to play the song from that section. Let the string relax below the notch before release to keep it silent. A stronger pull plays it louder. Touch a vibrating string to stop the song. The strings between its two supports start to settle on contact. The low notes linger a little longer than the high notes. You can pull the same string and release it to play again. Hold a string farther along the river to stop the song when it reaches that section. This also works while you pull the string. Lift before the melody arrives to let it pass. If another finger still touches the same section, a firm release stays silent. You can move the map while the song plays. Turn on sound effects to hear the song.

After you clear all 26 stones, pull a river string to play through to the Shrine. When the last note arrives, the view pulls back over the first bar of **Duel**. The Shrine sits in the upper right with space above the Guardian's perch. Pan or pinch to take control of the camera. After you defeat the Guardian, the music at Home stays in place.

- The phone profiles are **iPhone Duo**, **iPhone 17**, **iPhone 8 / SE**, **Galaxy Fold** and **Pixel 8**. The 8 and SE share a 375 × 667 screen.
- **iPad Air 11″** simulates an 820 × 1180 point screen with tablet insets. Use the same orientation and motion controls as on a phone.
- **MacBook Pro 16″** simulates a full-screen game at 1728 × 1117 points. Drag **Lid** from 0° to 135° or use the presets. Drag the camera globe to orbit the laptop. Select **Front**, **Left**, **Right** or **Above** for a fixed view. **Reset camera** keeps the lid angle. **Display only** enlarges the screen and shows a close-up of the notch. The gold line marks the 37-point top inset. Select **Laptop** to return to the same lid angle and camera position.
- On a phone or tablet, select an orientation. Use **Auto rotate** to lock or unlock it. On a foldable, select **Closed** or **Open** for a fixed position. Select **Closing** or **Opening** to move from the current angle, or drag **Hinge**. Select **Pause** to inspect the fold and **Resume** to continue in the same direction. The phone keeps its pose and the same game continues on the active screen.
- On **iPhone Duo**, try **Closed** followed by **Opening**. The cover dims as it tilts away. On the inner display, the moving half softens while the half you hold stays in focus. Hold **Hinge** to inspect the transition at any angle. Release it to let the image sharpen. Reduce Motion disables this effect.
- On a foldable, both screens show the same live game whenever you can see them. Each uses its own layout. **Auto** sends input to the cover as it moves across the inner screen, or when you turn the phone around. Select **Cover screen** to use the outside display at the current hinge angle. Select **Inner screen** to return to the inside. The caption identifies the active screen and its size.
- Select **World** to keep the camera fixed. The horizon, compass rose and shadow show the phone's position. **Follow** moves the camera to keep the game visible as you adjust **Elevation**. The globe in the lower left follows the device as you move the camera. Its red **N** marks the top of the device in its original orientation.
- In **Rotation**, drag the globe to tilt or turn the device. Drag around its rim to roll it. The gold equator moves with the device. The white wings stay level. The device holds its pose when you release it. You can also use the small globe while working in **Design**. The X, Y and Z sliders adjust gravity in the device axes.
- Select **Gyroscope** for continuous rotation in radians per second or **Acceleration** for linear acceleration in g. Drag the globe face to set X and Y together. Turn the rim for Z. Scroll over a slider to fine-tune its value. **Zero** clears the selected sensor. **Reset pose** stops motion and restores upright portrait.
- On the map in **Device**, drag **Tilt** beside the small globe up past 0° to reveal the sky above Home. Drag back to restore the map. This works with the panel hidden. You can also click the little star or **Night sky** to preview −32°. Adjust **Elevation** and **Pull** separately to see how tilt and overscroll reveal the stars. Select **Return to map** to go back to your previous position. Scroll over a hinge or camera slider to adjust by one degree, or over **Pull** to adjust by one point.

### Design

- In **River**, use the arrows on the painted strip to switch stages. Select a number to jump to that stone. Drag the stone to move it. Select the rock or the support and drag its gold corner to adjust the size. The stone keeps enough space for the foot of the support.
- In **Art**, drag a cutout on the map or select its thumbnail. The thumbnails include hidden objects and objects behind other scenery. Drag the gold corner to resize it. Select **+ Place**, use the arrows beside it to browse the section, choose a thumbnail and click the map to plant a copy. **Remove** deletes the selected copy.
- In **World**, choose the music and light for each stage or adjust the sun, shrine and swallows. **Cords** changes the globes and the timing of the river music.
- In **Board**, set the level rules and play the board in the preview. Tap the level name to restart.
- In **Cells**, pick a square in the preview or on the small board. Choose an opening piece from the tray or select **Auto** to let the level choose. Use **Obstacle** to change the obstacle and **Tile** to fill or cut squares at the ends of a column. Each column must have one continuous run of tiles.

Drag on the X and Y pad to move a stone, cutout, sun or shrine. One **Undo** reverses the whole drag. Scroll over a setting, drag its slider or use the minus and plus buttons. Turn the center cog to adjust the selected setting. Tap the page number or press **Tab** for more settings. **Reset** restores the original value of the selected setting. **Undo** and **Redo** work across tabs.

**Save** (Enter) checks the opening boards and applies your design to regular play. Playtest each level to check that you can win it. **Discard** (Escape) cancels changes since you opened the editor. Preview games leave campaign progress intact. Native builds store edits in `design.txt` beside the campaign save. Set `M3TE_SAVE_DIR` to try a design in a separate directory.

### Mobile progress editor

Pull both globes down to adjust the two volumes independently. To open the editor, drag the sound effects globe horizontally to the opposite edge of the map. Keep the same finger on the screen and pull down. The corner of the glass lifts toward the sound effects globe and follows it as you drag. On iPhone, a soft tap marks the turn. Pull down until you feel a second tap, then release. Move back up before release to cancel. The controls appear along the right edge. You can still pan and pinch the map.

While you hold the glass open, tap the icon or **swipelab.com** with a second finger to open [Swipelab](https://swipelab.com/) in the system browser. The link disappears when you release the globe.

Tap the pencil on the rail to edit the map. Select a stone, support or painted object. Drag the corner to resize it or tap **+** and **−** for five percentage points at a time. Tap the percentage to reset the size. Tap **+ Add**, pick a thumbnail and tap the map to place it. **Save** keeps the design and **Cancel** restores it. Both return to the progress controls.

Tap a numbered stone to set the current level. The upper arrow completes that level and plays the next unlock. For example, at 5 it unlocks 6. Tap the numbered jewel to replay the scene. The lower arrow reverses one step. Continue past 26 to the Shrine and Home. Tap **×** to close the mechanism and restore your campaign. These changes are temporary.

Replay **Home** to see white Mate join Pioneer above the Shrine. The final notes of *Für Elise* light one star for each stone. The stars form wings and settle on five curved wires. The birds land on the middle wire and sing in turn. Drag along a wire to play its notes and light the stars. Drag elsewhere or pinch to take control of the camera. Reduce Motion takes you straight to the perch after the reunion.

On macOS, run `M3TE_REPLAY_HOME=1 ./sx-out/macos/M3te` to open the progress editor at the Guardian victory with your sound settings. Tap **Home** to replay it.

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
- **Diegetic storybook chrome** (`src/views/candy.sx`): This module renders jewel medallions, gold bezels, parchment crests, responsive custom `M3teCrystal` em-pt typography (`Face.sizeForEm` with 3-layer lit/shaded lapidary crystal display bevels and emerald-cut HUD labels), gradient paints, contours, and elastic press springs.
- **Responsive layout and fold bridge** (`src/game/layout_tier.sx`, `src/platform/hinge.sx`): The tier solver adapts typography, spacing, and layouts across iPhone, iPad, Split View, and iPhone Duo cover and inner screens. On iOS 27.1+, `hinge.sx` reads live `UIHingeInteraction` angle and `UIView` reserved division and occlusion regions, and supports scripted captures (`M3TE_HINGE`, `M3TE_DISPLAY`).
- **World map** (`src/views/menu.sx`): This screen renders the scrolling 6-stage map (Winter, Spring, Summer, Autumn, Sky and Stars) in Scroll and tablet two-page Spread layouts with radial vellum margins, elastic map-end bounce, biome-moored level medallions (`src/game/medallions.sx`), unlock animations, and floating or docked level preview crests. It also renders top-edge 2D elastic-cord ornament globes (`src/game/globes.sx`) and wordless guide overlays (`src/game/guide.sx`).
- **River staff** (`src/game/river_sections.sx`): each stone owns one Fur Elise cadence phrase on its outgoing wire, 215 notes over the 26 stones. The beads on a wire space by the rhythm of the score. A cleared stone (1 star) plays its melody, 2 stars add the left-hand harmony and 3 stars add the swallow choir. The strings get warmer with each return of the A phrase. A wire never crosses a gate ridge: the last stone of a stage wires to the ridge's pass, and the river crosses the pass with no wire.
- **Stars sanctuary** (`src/game/sanctuary.sx`): after the Guardian falls, the Stars stage above the Shrine opens as a still star-pool with no stone, no HUD and no fail state. 5 constellation wires carry all 250 notes. A drag along a wire plays the notes it passes at the speed of the finger, and the map trails the finger. Pioneer and Mate answer one and two bars later, perch where the player played, and roost after 8 seconds of rest.
- **CoreMotion** (`src/platform/gyro.sx`): This module samples CoreMotion gravity, linear acceleration, and gyroscope rates (`MotionSample`) on iOS to drive the ornament globes. While the globes sleep, it reads the accelerometer alone at 20 Hz and divides it into gravity and linear acceleration (`GravitySplit`), so the gyroscope is off. Android does the same with the NDK sensors. The IMU and the `UIDevice` orientation notifications run only while the Map shows in the foreground. The module also runs scripted motion (`M3TE_MOTION`) for deterministic captures.
- **Board view** (`src/views/board_view.sx`): This screen renders the twilight velvet board, astrolabe special halos, icon-first crests, and vector crystal FX (`BoardGridView`). It adapts across Stack, Rail (vertical star-gauge arc), and folded Open Box (`4x8`) and Split Stack (`8x4`) trays joined by a 7-knuckle gold hinge seam. It adds tactical swap charge, pip, and counter feedback, score popups (`BoardPopupOverlay`), wordless guidance (`BoardGuideOverlay`), and the hardware-skinned 3D Glass Swift (`SwiftOverlayLayer`). While the layout, the Map zoom and the rumble hold still, `BoardPlate` bakes the backdrop, the velvet tray with its shadow, and the socket wells and recesses into one render target before the frame begins, and the screen draws them as one quad under the live layers.
- **Hinge audio and haptics** (`src/audio/hinge_audio.sx`): On foldable devices, hinge motion drives a playable G-major music-box comb, filtered page breath, 3 dB music ducking, and CoreHaptics detent and landmark cues.
- **App compositor** (`src/views/app_view.sx`): `AppSlide` animates the horizontal slide between `menu.sx` and `board_view.sx` with per-page clipping.

---

## Layout

| Path | Role |
|------|------|
| `main.sx` | Entry point, frame loop, GPU init, `UiRoot` and `UIRenderer` runtime, `M3TE_*` capture hooks |
| `build.sx` | Per-target build, framework, link flag, and asset bundle configuration |
| `src/game/` | Headless game model: board, combo pieces, 26 levels in 6 stages (`stages.sx`), the Stars sanctuary (`sanctuary.sx`), bot calibrator, responsive layout tiers (`layout_tier.sx`), board layout, animation, vector FX, 3D Glass Swift (`swift3d.sx`), wordless guide (`guide.sx`), ornament globes (`globes.sx`), biome medallions (`medallions.sx`), session, and swipe |
| `src/platform/gyro.sx` | iOS CoreMotion gravity, linear acceleration, and gyroscope sampler (`MotionSample`) plus scripted motion (`M3TE_MOTION`) for the ornament globes |
| `src/platform/hinge.sx` | Live iOS `UIHingeInteraction` and `UIView` reserved-region bridge, fold light and spine glow helpers, and scripted fold playback (`M3TE_HINGE`, `M3TE_DISPLAY`) |
| `src/views/candy.sx` | Diegetic storybook chrome, crystal-faceted em-pt typography, jewel medallions, parchment crests, and elastic press springs |
| `src/views/menu.sx` | Scrolling 6-stage world map (Scroll and two-page Spread) with the river staff, the procedural stage plates and the Stars star-pool, vellum margins, elastic map-end bounce, biome-moored level medallions, level preview crests, top-edge 2D elastic-cord ornament globes, and wordless guide overlays |
| `src/views/board_view.sx` | Twilight velvet board (Stack, Rail, Open Box, and Split Stack trays), astrolabe special halos, plucked score arch and vertical gauge, tactical swap feedback, icon-first crests, vector FX, popups, `BoardGuideOverlay`, and 3D Swift overlay |
| `src/views/app_view.sx` | Horizontal page slide compositor (`AppSlide`) between map and board |
| `src/audio/` | The game's audio over the `sx` std mixer (`audio_mixer.sx`): 6 streamed map stage tracks, the world hush, and the song clock. Stage rhythm tables and their queries (`rhythm_meta.sx`, `rhythm_tables.sx`). 66 warm G-major SFX clips, a 16-voice plucked string bank (`strings.sx`), procedural globe-clink and hinge music-box synthesis (`synth.sx`, `hinge_audio.sx`), iOS RemoteIO / Android AAudio / SDL3 backends, and iOS haptics (`haptics.sx`) |
| `src/save/` | Atomic v3 local persistence (`stars[26]`, `level_best[26]`, `sfx_on`, `music_on`, `seen_tips`) for files and web `localStorage` (`save_wasm.c`) |
| `tests/` | Native `sx test` suite (`tests/*.test.sx` and `tests/helpers.sx`) |
| `scripts/` | Physical device install and App Store / Google Play release scripts (`install_iphone.sh`, `build_ipa.sh`, `build_aab.sh`, `version.py`, `release.py`) |
| `tools/` | Level calibrator (`calibrate_levels.sx`), WAV pitch checker (`measure_pitch.py`), stage stem analyzer (`audio_rhythm/analyze_stems.py`), Ogg Opus track encoder (`audio_rhythm/encode_tracks.sx`), and golden capture script (`regen_goldens.sh`) |
| `goldens/` | Reference screenshots for visual comparison |
| `icons/` | App icon source (`AppIcon.png`) |
| `store/` | App Store metadata, screenshots, and shared release notes |

---

## Capture hooks

Capture hooks are startup-only environment variables that do not alter normal play. When you set any capture hook, the app mutes audio and skips save writes.

On `simctl launch`, prefix each variable with `SIMCTL_CHILD_` and pass `--terminate-running-process` so a fresh process reads the values. On macOS, pass them in the shell environment (`M3TE_FX=11 ./sx-out/macos/M3te`).

| Variable | Effect |
|----------|--------|
| `M3TE_START_LEVEL=n` | Start directly on level `n` (`1..26`) instead of the world map |
| `M3TE_SHOW_COMBOS=1` | Place all 5 special pieces (horizontal Rocket, vertical Rocket, Bomb, Seeker, Disco Ball) on row 3 |
| `M3TE_DEMO_PROGRESS=n` | Seed in-memory demo progress for the first `n` levels (`0..26`) |
| `M3TE_MAP_FOCUS=n` | Focus the world map on level `n` (`1..26`) at startup |
| `M3TE_MAP_PREVIEW=n` | Focus level `n` (`1..26`) and open its level preview crest on the world map |
| `M3TE_ANIM_TIME=t` | Pin the animation clock at `t` seconds (`0` = rest) |
| `M3TE_T=<ms>` | Pin scene capture time at `<ms>` milliseconds (also sets `M3TE_ANIM_TIME` in seconds when unset) |
| `M3TE_TIPS=<mask>` | Override the `seen_tips` guidance bitmask (decimal or hex, e.g. `0` or `0x07FF`) |
| `M3TE_MOTION=<script>` | Run a scripted motion profile (`tilt20`, `tilt_left20`, `jerk_right`, `roll_right`, `flat`) for the ornament globes |
| `M3TE_HINGE=<script>` | Run a scripted hinge pose or sweep (`closed`, `peeking`, `half_open`, `book_120`, `flat_open`, `opening`, `closing`, or keyframe list) |
| `M3TE_HINGE_T=<sec>` | Pin a scripted hinge sweep at `<sec>` seconds for deterministic captures |
| `M3TE_HINGE_LOG=<path>` | Write timestamped hinge audio and haptic events to `<path>` |
| `M3TE_DISPLAY=<preset>` | Override viewport dimensions (`<W>x<H>`, `duo_cover`, `duo_inner_portrait`, or `duo_inner_landscape`) for layout captures |
| `M3TE_REDUCE_MOTION=1` | Force reduced-motion physics (critically damped bounce and muted hinge chimes) |
| `M3TE_PRINT_DUO_METRICS=1` | Print live viewport, safe-area, reserved-region, and hinge telemetry once per form change |
| `M3TE_BENCH=<mode>` | Run a 600-frame frame-time benchmark (`map_active`, `board_tip`, `board_plain`) and print `[BENCH]` stats |
| `M3TE_TRANS=t` | Pin the menu-to-board slide transition at progress `t` (`0.0..1.0`) |
| `M3TE_SELECT=i` | Select cell index `i` (`row * 8 + col`) at `since = clock` |
| `M3TE_SELECT_LIVE=i` | Select cell index `i` with `since = clock - 1.0` to show steady-state selection |
| `M3TE_FX=n` | Commit the `n`-th legal swap and advance animation and FX to `M3TE_ANIM_TIME` |
| `M3TE_BADSWAP=n` | Commit the `n`-th illegal adjacent pair and advance rebound animation to `M3TE_ANIM_TIME` |
| `M3TE_TARGET=score` | Override the current board target score (`0` triggers a win state) |
| `M3TE_MOVE_LIMIT=n` | Override the current board move limit (`0` triggers a lose state) |
| `M3TE_RESTART=1` | Restart the board on seed `1337` after applying overrides |
| `M3TE_SCENE=id` | Launch a verification scene (`map`, `preview`, `board`, `tip_*`, `tac_*`, `globes_*`, `globe_*`, `med_*`, `F1`, `F3`, `F3_L15`, `S1`–`S3`, `V1_L1`, `V1_L5`, `V2`, `V3_CROSS`, `V3_MEGA`, `V4`–`V9`, `B1`–`B5`, `B6_ROCKET`, `B6_BOMB`, `X1`) at `M3TE_T` or `M3TE_ANIM_TIME` |
| `M3TE_ANNOTATE=1` | Draw ground-point, shadow, and altitude telemetry overlays on active 3D Swifts |
| `M3TE_FORCE_WIN=stars` | Show a completed win crest (`2` for 2 stars, any other nonzero value for 3 stars) with new-best state |
| `M3TE_FORCE_LOSE=1` | Show a completed lose crest at 82% of the 1-star score goal |
| `M3TE_FPS=1` | Show the corner FPS overlay (triggers capture mode: mutes audio and skips save writes) |

On debuggable Android builds, `SxApp.onCreate` reads `--es` launch intent extras: `m3te_scene`, `m3te_time`, `m3te_annotate`, `m3te_t`, `m3te_tips`, `m3te_motion`, and `m3te_bench`. Release Android builds ignore these intent extras.

`M3TE_OPENGL=1` selects OpenGL on macOS, and `M3TE_SAVE_DIR=<path>` overrides the local save directory. `M3TE_RHYTHM_METRONOME=1` (on Android, the intent extra `m3te_rhythm_metronome=1`) shows a disc in the top-right corner that flashes on each beat of the playing stage, and in gold with a screen-edge flash on each downbeat. The flashes follow the song clock after the output latency, so they show whether the picture and the sound agree on a device or over Bluetooth.

Example capture of a resting board on iOS Simulator:

```bash
SIMCTL_CHILD_M3TE_ANIM_TIME=0 xcrun simctl launch --terminate-running-process \
  "$udid" co.swipelab.m3te
sleep 2 && xcrun simctl io "$udid" screenshot goldens/p6_idle_t0.png
```

Run `bash tools/regen_goldens.sh` on a booted simulator to regenerate the reference screenshot set. Inspect iOS audio cue order with:

```bash
xcrun simctl spawn "$udid" log show --last 30s \
  --predicate 'eventMessage CONTAINS "[sx] audio"' --style compact
```

---

## Assets

- **Art**: Original hand-painted crystal sprites (`assets/gems/gems.png`, `assets/gems/specials.png`) and UI chrome atlas (`assets/ui/chrome.png`). Match shards, glints, blast rings, and filaments render procedurally as vector paths. Original map and icon art live in `assets/map/world_map.jpg` (the painted base map), the stage plate slots `assets/map/stage_N_ground_0.jpg`, `stage_N_ground_1.jpg` and `stage_N_cutouts.png` (a stage without them draws its procedural plate), `assets/map/world_map_blur.jpg` (board backdrop), and `icons/AppIcon.png`.
- **SFX**: 66 warm G-major clips live in `assets/audio/sfx/` (mono, signed 16-bit PCM WAV at 44100 Hz or 48000 Hz). `src/audio/synth.sx` adds procedural globe-clink synthesis. See `assets/audio/sfx/LICENSE.txt` for the full cue list and ownership. Measure clip pitch with `python3 tools/measure_pitch.py <file.wav>`.
- **Music**: each of the 6 map stages streams a 48 kHz stereo Ogg Opus track from `assets/audio/music/` through `MusicStream` (`src/audio/audio_mixer.sx`) and the std mixer, with the pure `sx` codecs of `modules/std/audio/ogg.sx` and `modules/std/audio/opus.sx`. A track loops sample-exactly, and a stage that plays again resumes 80 ms before the bar where it stopped. A stage change crossfades on the next bar downbeat. Stages 1 to 5 play `map-g-major-atmosphere.opus` and stage 6 plays `map-upbeat-g-major-flow.opus`. See `assets/audio/music/LICENSE.txt`. Plucked strings and stone notes duck the music (the world hush). Toggle music and SFX with the ornament globes on the world map.
- **Music tracks**: put the 48 kHz WAV mixes (16-bit or 24-bit PCM, or 32-bit float, mono or stereo) in `assets/audio/tracks/`, then run `sx build tools/audio_rhythm/encode_tracks.sx -o sx-out/encode_tracks` and `sx-out/encode_tracks`. The tool writes `assets/audio/music/<name>.opus` for each `<name>.wav`, in stereo at 96 kbps. `--src DIR`, `--out DIR` and `--bitrate BPS` set other directories and another bit rate. Git ignores `assets/audio/tracks/`, and `build.sx` bundles each directory under `assets/` except the source directories of `SOURCE_ASSET_DIRS`.
- **Rhythm**: `python3 tools/audio_rhythm/analyze_stems.py --stems <dir>` reads one folder of 48 kHz WAV stems for each stage (`Morning Dew`, `Friendship`, `Defeat`, `Endure`, `Duel`, `Breathe`, for stages 1 to 6) and writes the beats, downbeats, sections and 10 Hz `pulse`, `swell` and `climax` envelopes to `src/audio/rhythm_tables.sx`. The stems stay outside `assets/`. A stage with no folder gets a placeholder grid, and the committed tables are placeholder grids. `rhythm_sample_at` in `src/audio/rhythm_meta.sx` reads a stage's rhythm at a song frame. Run the analyzer tests with `python3 -m unittest discover -s tools/audio_rhythm` (numpy, and `sx` on `PATH` for the compile check).
- **Fonts**: Custom `M3teCrystal` TrueType family (`assets/fonts/M3teCrystal-Display.ttf`, `M3teCrystal-FacetLight.ttf`, `M3teCrystal-FacetDark.ttf`, and `M3teCrystal-HUD.ttf`) generated by `tools/m3te_crystal/`.

---

## Conventions

- Write game code in `sx` and limit FFI to system frameworks.
- Keep capture hooks startup-only and environment-guarded.
- Compare goldens across the board and HUD region, not the device status bar.
