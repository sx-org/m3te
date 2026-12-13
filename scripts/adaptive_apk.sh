#!/usr/bin/env bash
set -euo pipefail

apk="$1"
tools="$2"
platform="$3"
stored="$4"
shift 4
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

package="$("$tools/aapt2" dump badging "$apk" | sed -n '1p')"
version="$(sed -n "s/.*versionName='\([^']*\)'.*/\1/p" <<< "$package")"
code="$(sed -n "s/.*versionCode='\([0-9]*\)'.*/\1/p" <<< "$package")"
bash scripts/android_resources.sh "$work" "$tools/aapt2" -I "$platform/android.jar" \
  --replace-version --version-name "$version" --version-code "$code"
unzip -q "$apk" 'lib/*' 'assets/*' classes.dex -d "$work"
(
  cd "$work"
  zip -q -r -0 resources.apk lib
  zip -q -r -n "$stored" resources.apk classes.dex assets
)
"$tools/zipalign" -P 16 4 "$work/resources.apk" "$work/aligned.apk"
"$tools/apksigner" sign "$@" --out "$apk" "$work/aligned.apk"
