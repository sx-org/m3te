#!/usr/bin/env bash
# Only the center 72 dp of an adaptive icon's 108 dp canvas is visible at rest.
set -euo pipefail

work="$1"
aapt="$2"
shift 2
mkdir -p "$work/res/drawable-nodpi"
cp -R android/res/. "$work/res/"
sips -z 432 432 icons/AppIcon.png --out "$work/res/drawable-nodpi/swallows.png" >/dev/null
"$aapt" compile --dir "$work/res" -o "$work/res.zip"
"$aapt" link --manifest android/AndroidManifest.xml -o "$work/resources.apk" "$@" "$work/res.zip"
