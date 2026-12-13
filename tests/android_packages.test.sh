#!/usr/bin/env bash
# Run after building the APK and the Play bundle with the same version.
set -euo pipefail

apk="${1:?Pass the APK and AAB paths.}"
aab="${2:?Pass the AAB path.}"
aapt2="$(ls -1 "$ANDROID_HOME"/build-tools/*/aapt2 | sort -V | tail -1)"
if command -v bundletool >/dev/null; then
  tool=(bundletool)
else
  tool=(java -Duser.home="$HOME" -jar "${SAK_CACHE:-$HOME/.cache}/bundletool-all-1.17.2.jar")
fi

manifest="$("${tool[@]}" dump manifest --bundle="$aab")"
badging="$("$aapt2" dump badging "$apk")"
launcher=res/mipmap-anydpi-v26/ic_launcher.xml
"$aapt2" dump xmltree "$apk" --file "$launcher" | grep 'E: adaptive-icon'
unzip -Z1 "$aab" | grep -Fx "base/$launcher"
python3 - "$badging" "$manifest" <<'PY'
import re
import sys
import xml.etree.ElementTree as ET

apk, xml = sys.argv[1:]
bundle = ET.fromstring(xml)
sdk = bundle.find('uses-sdk')
android = '{http://schemas.android.com/apk/res/android}'
for name, key, expected in [('minSdkVersion', 'minSdkVersion|sdkVersion', '26'),
                            ('targetSdkVersion', 'targetSdkVersion', '36')]:
    match = re.search(rf"^(?:{key}):'(\d+)'", apk, re.M)
    actual = (match.group(1) if match else None, sdk.get(android + name))
    if actual != (expected, expected):
        sys.exit(f'{name} must be {expected}. APK and bundle have {actual}.')
for key in ['versionName', 'versionCode']:
    value = bundle.attrib[android + key]
    if f"{key}='{value}'" not in apk.splitlines()[0]:
        sys.exit(f'APK and bundle disagree on {key}.')
print('APK and bundle target API 36 with minimum API 26 and matching versions.')
PY
