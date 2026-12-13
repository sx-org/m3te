#!/usr/bin/env bash
# Usage: scripts/smoke_touch_ios_sim.sh [--no-build] [--udid <sim-udid>]
#
# Builds co.swipelab.m3te for ios-sim (unless --no-build), installs cleanly on
# an iOS Simulator, and drives live UIKit touches via XCUITest on a cold launch
# (no M3TE_SCENE hooks) to verify zero swallowed touches at rest and mid-zoom.
set -euo pipefail

usage() {
  sed -n '2,6p' "$0" >&2
  exit 2
}

sx="${SX:-sx}"
bundle_id="co.swipelab.m3te"
do_build=1
udid=""

while [ $# -gt 0 ]; do
  case "$1" in
    --no-build) do_build=0 ;;
    --udid) [ $# -ge 2 ] || usage; udid="$2"; shift ;;
    -h|--help) usage ;;
    *) usage ;;
  esac
  shift
done

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$sx" in
  */*) sx="$(python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$sx")" ;;
esac

if [ "$do_build" -eq 1 ]; then
  if ! command -v "$sx" >/dev/null 2>&1 && [ ! -x "$sx" ]; then
    echo "sx binary not found: $sx" >&2
    exit 1
  fi
  echo "== Building ios-sim for live touch smoke test"
  (cd "$root" && "$sx" build --target ios-sim main.sx)
fi

app_bundle="$root/sx-out/ios/M3te.app"
if [ ! -d "$app_bundle" ]; then
  echo "Simulator app bundle not found: $app_bundle" >&2
  exit 1
fi

pick_simulator() {
  python3 - <<'PY'
import json
import subprocess
import sys

raw = subprocess.check_output(['xcrun', 'simctl', 'list', 'devices', '-j'], text=True)
data = json.loads(raw)
booted_iphone = None
avail_iphone = None
for runtime, devices in data.get('devices', {}).items():
    if 'iOS' not in runtime:
        continue
    for dev in devices:
        if not dev.get('isAvailable', True):
            continue
        name = dev.get('name', '')
        if 'iPhone' not in name or 'Duo' in name:
            continue
        if dev.get('state') == 'Booted':
            booted_iphone = dev['udid']
            break
        if avail_iphone is None:
            avail_iphone = dev['udid']
    if booted_iphone:
        break
if booted_iphone:
    print(f'BOOTED {booted_iphone}')
elif avail_iphone:
    print(f'SHUTDOWN {avail_iphone}')
else:
    sys.exit('No available iPhone simulator found.')
PY
}

boot_sim=0
if [ -z "$udid" ]; then
  picked="$(pick_simulator)"
  sim_state="${picked%% *}"
  udid="${picked#* }"
  if [ "$sim_state" != "BOOTED" ]; then
    boot_sim=1
  fi
fi

stop_sim_app() {
  local status=$?
  xcrun simctl terminate "$udid" "$bundle_id" 2>/dev/null || true
  if [ "$boot_sim" -eq 1 ]; then
    xcrun simctl shutdown "$udid" 2>/dev/null || true
  fi
  exit "$status"
}
trap stop_sim_app EXIT

if [ "$boot_sim" -eq 1 ]; then
  echo "== Booting iPhone simulator $udid"
  xcrun simctl boot "$udid"
  xcrun simctl bootstatus "$udid" -b
fi

echo "== Installing clean $bundle_id on simulator $udid"
xcrun simctl terminate "$udid" "$bundle_id" 2>/dev/null || true
xcrun simctl uninstall "$udid" "$bundle_id" 2>/dev/null || true
xcrun simctl install "$udid" "$app_bundle"

cache_dir="${TMPDIR:-/tmp}/m3te-touch-smoke-uitest"
proj="$cache_dir/M3teTouchSmoke.xcodeproj"
src="$cache_dir/M3teTouchSmokeTests"
dd="$cache_dir/DerivedData"
mkdir -p "$proj/xcshareddata/xcschemes" "$src"

cat > "$src/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleDevelopmentRegion</key>
	<string>en</string>
	<key>CFBundleExecutable</key>
	<string>$(EXECUTABLE_NAME)</string>
	<key>CFBundleIdentifier</key>
	<string>$(PRODUCT_BUNDLE_IDENTIFIER)</string>
	<key>CFBundleInfoDictionaryVersion</key>
	<string>6.0</string>
	<key>CFBundleName</key>
	<string>$(PRODUCT_NAME)</string>
	<key>CFBundlePackageType</key>
	<string>BNDL</string>
	<key>CFBundleShortVersionString</key>
	<string>1.0</string>
	<key>CFBundleVersion</key>
	<string>1</string>
</dict>
</plist>
PLIST

cat > "$src/SmokeTouchTests.swift" <<'SWIFT'
import XCTest
import UIKit

final class SmokeTouchTests: XCTestCase {
    private func sampleRGBA(_ img: UIImage, x0: Double, y0: Double, x1: Double, y1: Double, grid: Int = 24) -> [UInt8] {
        guard let cg = img.cgImage else { return [] }
        let w = cg.width
        let h = cg.height
        let bytesPerRow = w * 4
        var buf = [UInt8](repeating: 0, count: h * bytesPerRow)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &buf,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return [] }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        var out: [UInt8] = []
        out.reserveCapacity(grid * grid * 3)
        for gy in 0..<grid {
            let fy = y0 + (y1 - y0) * (Double(gy) + 0.5) / Double(grid)
            let py = max(0, min(h - 1, Int(fy * Double(h))))
            for gx in 0..<grid {
                let fx = x0 + (x1 - x0) * (Double(gx) + 0.5) / Double(grid)
                let px = max(0, min(w - 1, Int(fx * Double(w))))
                let off = py * bytesPerRow + px * 4
                out.append(buf[off])
                out.append(buf[off + 1])
                out.append(buf[off + 2])
            }
        }
        return out
    }

    private func meanAbsDiff(_ a: [UInt8], _ b: [UInt8]) -> Double {
        let n = min(a.count, b.count)
        guard n > 0 else { return 0 }
        var sum: Double = 0
        for i in 0..<n {
            sum += abs(Double(a[i]) - Double(b[i]))
        }
        return sum / Double(n)
    }

    // The gems have saturated colours. The snow and river on the first map have similar brightness.
    private func showsGemGrid(_ rgb: [UInt8]) -> Bool {
        guard !rgb.isEmpty else { return false }
        var saturated = 0
        for i in stride(from: 0, to: rgb.count, by: 3) {
            let r = rgb[i], g = rgb[i + 1], b = rgb[i + 2]
            if max(r, g, b) - min(r, g, b) > 90 { saturated += 1 }
        }
        return saturated * 10 > rgb.count / 3
    }

    private func meanLuma(_ s: [UInt8]) -> Double {
        let px = s.count / 3
        guard px > 0 else { return 0 }
        var sum: Double = 0
        for i in 0..<px {
            let r = Double(s[i * 3])
            let g = Double(s[i * 3 + 1])
            let b = Double(s[i * 3 + 2])
            sum += 0.299 * r + 0.587 * g + 0.114 * b
        }
        return sum / Double(px)
    }

    private func isMostlyWhite(_ s: [UInt8]) -> Bool {
        guard !s.isEmpty else { return true }
        var white = 0
        let px = s.count / 3
        for i in 0..<px {
            if s[i * 3] > 245 && s[i * 3 + 1] > 245 && s[i * 3 + 2] > 245 {
                white += 1
            }
        }
        return Double(white) / Double(px) > 0.85
    }

    private func captureMain() -> [UInt8] {
        sampleRGBA(XCUIScreen.main.screenshot().image, x0: 0.10, y0: 0.15, x1: 0.90, y1: 0.90)
    }

    private func captureBoardGrid() -> [UInt8] {
        sampleRGBA(XCUIScreen.main.screenshot().image, x0: 0.08, y0: 0.30, x1: 0.92, y1: 0.72)
    }

    private func waitSettledScreen(timeout: TimeInterval = 15.0) -> [UInt8] {
        let deadline = Date().addingTimeInterval(timeout)
        var prev = captureMain()
        while Date() < deadline {
            Thread.sleep(forTimeInterval: 0.45)
            let cur = captureMain()
            if !isMostlyWhite(cur) && meanAbsDiff(prev, cur) < 4.5 {
                return cur
            }
            prev = cur
        }
        return prev
    }

    func testAlwaysInteractiveColdLaunchAndTransitions() {
        continueAfterFailure = false
        let app = XCUIApplication(bundleIdentifier: "co.swipelab.m3te")
        app.terminate()
        app.launch()

        // 1. Cold launch settles on World Map without any M3TE_SCENE capture env vars.
        let mapInit = waitSettledScreen()
        XCTAssertFalse(isMostlyWhite(mapInit), "App stayed on white launch screen")
        XCTAssertFalse(showsGemGrid(mapInit), "Expected the winter map at launch")
        let mapInitLuma = meanLuma(mapInit)
        NSLog("M3TE_SMOKE mapInitLuma=%.2f", mapInitLuma)

        let lvl1 = app.coordinate(withNormalizedOffset: CGVector(dx: 0.455, dy: 0.845))
        let backChip = app.coordinate(withNormalizedOffset: CGVector(dx: 0.090, dy: 0.105))

        // 2. Cold-launch Level I tap enters the Board (guards against TestFlight touch deadlock).
        lvl1.press(forDuration: 0.14)
        Thread.sleep(forTimeInterval: 0.95)
        let boardRef = waitSettledScreen(timeout: 5.0)
        let enterDiff = meanAbsDiff(mapInit, boardRef)
        NSLog("M3TE_SMOKE enterBoardDiff=%.2f", enterDiff)
        XCTAssertGreaterThan(enterDiff, 20.0, "Cold-launch Level I tap did not enter Board (diff=\(enterDiff))")
        XCTAssertTrue(showsGemGrid(boardRef), "The first level did not show the gem grid")

        // 3. Board gem swap responds immediately.
        let gridBefore = captureBoardGrid()
        let gemA = app.coordinate(withNormalizedOffset: CGVector(dx: 0.44, dy: 0.495))
        let gemB = app.coordinate(withNormalizedOffset: CGVector(dx: 0.56, dy: 0.495))
        gemA.press(forDuration: 0.03, thenDragTo: gemB)
        Thread.sleep(forTimeInterval: 1.1)
        let gridAfter = captureBoardGrid()
        let swapDiff = meanAbsDiff(gridBefore, gridAfter)
        NSLog("M3TE_SMOKE boardSwapDiff=%.2f", swapDiff)
        XCTAssertGreaterThan(swapDiff, 4.0, "Board gem swap produced no response (diff=\(swapDiff))")

        // 4. Back chip returns to World Map (now un-vignetted after TIP_MAP_START cleared).
        backChip.tap()
        Thread.sleep(forTimeInterval: 0.95)
        let mapRef = waitSettledScreen(timeout: 5.0)
        let mapLuma = meanLuma(mapRef)
        let backFromBoardDiff = meanAbsDiff(boardRef, mapRef)
        NSLog("M3TE_SMOKE mapLuma=%.2f backFromBoardDiff=%.2f", mapLuma, backFromBoardDiff)
        XCTAssertGreaterThan(mapLuma, 125.0, "Back chip did not return to bright World Map (luma=\(mapLuma))")
        XCTAssertGreaterThan(backFromBoardDiff, 40.0, "Back chip stayed on Board (diff=\(backFromBoardDiff))")

        // 5. World Map drag scrolls smoothly and returns to Level I.
        let dragTop = app.coordinate(withNormalizedOffset: CGVector(dx: 0.50, dy: 0.42))
        let dragBot = app.coordinate(withNormalizedOffset: CGVector(dx: 0.50, dy: 0.72))
        dragTop.press(forDuration: 0.04, thenDragTo: dragBot)
        Thread.sleep(forTimeInterval: 0.55)
        let scrolledMap = captureMain()
        let scrollDiff = meanAbsDiff(mapRef, scrolledMap)
        NSLog("M3TE_SMOKE mapScrollDiff=%.2f", scrollDiff)
        XCTAssertGreaterThan(scrollDiff, 15.0, "World Map drag did not scroll (diff=\(scrollDiff))")

        let dragLow = app.coordinate(withNormalizedOffset: CGVector(dx: 0.50, dy: 0.78))
        let dragHigh = app.coordinate(withNormalizedOffset: CGVector(dx: 0.50, dy: 0.22))
        dragLow.press(forDuration: 0.04, thenDragTo: dragHigh)
        Thread.sleep(forTimeInterval: 0.35)
        dragLow.press(forDuration: 0.04, thenDragTo: dragHigh)
        Thread.sleep(forTimeInterval: 0.85)
        _ = waitSettledScreen(timeout: 4.0)

        // 6. Mid-to_game Back tap is never swallowed (reverses back to World Map).
        lvl1.press(forDuration: 0.14)
        Thread.sleep(forTimeInterval: 0.10)
        backChip.tap()
        Thread.sleep(forTimeInterval: 0.95)
        let afterMidToGameBack = waitSettledScreen(timeout: 5.0)
        let midToGameMapDiff = meanAbsDiff(mapRef, afterMidToGameBack)
        let midToGameGridLuma = meanLuma(captureBoardGrid())
        NSLog("M3TE_SMOKE midToGameMapDiff=%.2f midToGameGridLuma=%.2f", midToGameMapDiff, midToGameGridLuma)
        XCTAssertLessThan(midToGameMapDiff, 16.0, "Mid-to_game Back tap was swallowed (mapDiff=\(midToGameMapDiff))")
        XCTAssertGreaterThan(midToGameGridLuma, 125.0, "Mid-to_game Back tap stayed on Board (gridLuma=\(midToGameGridLuma))")

        // 7. Mid-to_menu Level I tap is never swallowed (re-enters Board).
        lvl1.press(forDuration: 0.14)
        Thread.sleep(forTimeInterval: 0.95)
        _ = waitSettledScreen(timeout: 4.0)
        backChip.tap()
        Thread.sleep(forTimeInterval: 0.28)
        let midZoomLvl1 = app.coordinate(withNormalizedOffset: CGVector(dx: 0.460, dy: 0.805))
        midZoomLvl1.press(forDuration: 0.14)
        Thread.sleep(forTimeInterval: 0.95)
        let afterMidToMenuRetap = waitSettledScreen(timeout: 5.0)
        let midToMenuMapDiff = meanAbsDiff(mapRef, afterMidToMenuRetap)
        NSLog("M3TE_SMOKE midToMenuRetapMapDiff=%.2f", midToMenuMapDiff)
        XCTAssertGreaterThan(midToMenuMapDiff, 40.0, "Mid-to_menu Level I tap was swallowed (mapDiff=\(midToMenuMapDiff))")
        XCTAssertTrue(showsGemGrid(afterMidToMenuRetap), "The level tap did not reopen the gem grid")

        // 8. Left-edge swipe-back on Board returns to World Map.
        let edgeStart = app.coordinate(withNormalizedOffset: CGVector(dx: 0.015, dy: 0.50))
        let edgeEnd = app.coordinate(withNormalizedOffset: CGVector(dx: 0.72, dy: 0.50))
        edgeStart.press(forDuration: 0.02, thenDragTo: edgeEnd)
        Thread.sleep(forTimeInterval: 0.95)
        let afterSwipeBack = waitSettledScreen(timeout: 5.0)
        let swipeMapDiff = meanAbsDiff(mapRef, afterSwipeBack)
        let swipeGridLuma = meanLuma(captureBoardGrid())
        NSLog("M3TE_SMOKE swipeBackMapDiff=%.2f swipeGridLuma=%.2f", swipeMapDiff, swipeGridLuma)
        XCTAssertLessThan(swipeMapDiff, 16.0, "Left-edge swipe-back did not return to World Map (mapDiff=\(swipeMapDiff))")
        XCTAssertGreaterThan(swipeGridLuma, 125.0, "Left-edge swipe-back stayed on Board (gridLuma=\(swipeGridLuma))")
    }
}
SWIFT

cat > "$proj/project.pbxproj" <<'PBX'
// !$*UTF8*$!
{
	archiveVersion = 1;
	classes = {
	};
	objectVersion = 56;
	objects = {
		100000010000000000000001 /* SmokeTouchTests.swift in Sources */ = {isa = PBXBuildFile; fileRef = 200000010000000000000001 /* SmokeTouchTests.swift */; };
		200000010000000000000001 /* SmokeTouchTests.swift */ = {isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = SmokeTouchTests.swift; sourceTree = "<group>"; };
		200000020000000000000001 /* Info.plist */ = {isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; };
		200000030000000000000001 /* M3teTouchSmokeTests.xctest */ = {isa = PBXFileReference; explicitFileType = wrapper.cfbundle; includeInIndex = 0; path = M3teTouchSmokeTests.xctest; sourceTree = BUILT_PRODUCTS_DIR; };
		300000010000000000000001 /* Frameworks */ = {isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = (); runOnlyForDeploymentPostprocessing = 0; };
		400000010000000000000001 = {
			isa = PBXGroup;
			children = (
				400000020000000000000001 /* M3teTouchSmokeTests */,
				400000030000000000000001 /* Products */,
			);
			sourceTree = "<group>";
		};
		400000020000000000000001 /* M3teTouchSmokeTests */ = {
			isa = PBXGroup;
			children = (
				200000010000000000000001 /* SmokeTouchTests.swift */,
				200000020000000000000001 /* Info.plist */,
			);
			path = M3teTouchSmokeTests;
			sourceTree = "<group>";
		};
		400000030000000000000001 /* Products */ = {
			isa = PBXGroup;
			children = (
				200000030000000000000001 /* M3teTouchSmokeTests.xctest */,
			);
			name = Products;
			sourceTree = "<group>";
		};
		500000010000000000000001 /* M3teTouchSmokeTests */ = {
			isa = PBXNativeTarget;
			buildConfigurationList = 700000020000000000000001 /* Build configuration list for PBXNativeTarget "M3teTouchSmokeTests" */;
			buildPhases = (
				600000010000000000000001 /* Sources */,
				300000010000000000000001 /* Frameworks */,
			);
			buildRules = ();
			dependencies = ();
			name = M3teTouchSmokeTests;
			productName = M3teTouchSmokeTests;
			productReference = 200000030000000000000001 /* M3teTouchSmokeTests.xctest */;
			productType = "com.apple.product-type.bundle.ui-testing";
		};
		500000020000000000000001 /* Project object */ = {
			isa = PBXProject;
			attributes = {
				BuildIndependentTargetsInParallel = 1;
				LastSwiftUpdateCheck = 1600;
				LastUpgradeCheck = 1600;
			};
			buildConfigurationList = 700000010000000000000001 /* Build configuration list for PBXProject */;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = en;
			hasScannedForEncodings = 0;
			knownRegions = (en, Base);
			mainGroup = 400000010000000000000001;
			productRefGroup = 400000030000000000000001 /* Products */;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				500000010000000000000001 /* M3teTouchSmokeTests */,
			);
		};
		600000010000000000000001 /* Sources */ = {
			isa = PBXSourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
				100000010000000000000001 /* SmokeTouchTests.swift in Sources */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
		700000010000000000000001 /* Build configuration list for PBXProject */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				800000010000000000000001 /* Debug */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Debug;
		};
		700000020000000000000001 /* Build configuration list for PBXNativeTarget "M3teTouchSmokeTests" */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				800000020000000000000001 /* Debug */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Debug;
		};
		800000010000000000000001 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				IPHONEOS_DEPLOYMENT_TARGET = 17.0;
				SDKROOT = iphoneos;
				SWIFT_VERSION = 5.0;
				TARGETED_DEVICE_FAMILY = "1,2";
			};
			name = Debug;
		};
		800000020000000000000001 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				CODE_SIGNING_ALLOWED = NO;
				GENERATE_INFOPLIST_FILE = NO;
				INFOPLIST_FILE = M3teTouchSmokeTests/Info.plist;
				PRODUCT_BUNDLE_IDENTIFIER = co.swipelab.m3te.TouchSmokeTests;
				PRODUCT_NAME = "$(TARGET_NAME)";
				USES_XCTRUNNER = YES;
			};
			name = Debug;
		};
	};
	rootObject = 500000020000000000000001 /* Project object */;
}
PBX

cat > "$proj/xcshareddata/xcschemes/M3teTouchSmokeTests.xcscheme" <<'SCHEME'
<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion = "1600" version = "1.7">
   <TestAction buildConfiguration = "Debug" selectedDebuggerIdentifier = "Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier = "Xcode.DebuggerFoundation.Launcher.LLDB" shouldUseLaunchSchemeArgsEnv = "YES">
      <Testables>
         <TestableReference skipped = "NO">
            <BuildableReference BuildableIdentifier = "primary" BlueprintIdentifier = "500000010000000000000001" BuildableName = "M3teTouchSmokeTests.xctest" BlueprintName = "M3teTouchSmokeTests" ReferencedContainer = "container:M3teTouchSmoke.xcodeproj">
            </BuildableReference>
         </TestableReference>
      </Testables>
   </TestAction>
</Scheme>
SCHEME

echo "== Running live XCUITest touch suite on simulator $udid"
xcodebuild test \
  -project "$proj" \
  -scheme M3teTouchSmokeTests \
  -destination "platform=iOS Simulator,id=$udid" \
  -derivedDataPath "$dd" \
  CODE_SIGNING_ALLOWED=NO
