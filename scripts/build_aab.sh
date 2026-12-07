#!/usr/bin/env bash
# Usage: scripts/build_aab.sh --version <x.y.z> --build <n> --out <path.aab> [--apk <path.apk>] [--keystore <path> --key-alias <a> [--store-pass <p>] [--key-pass <p>]]
#
# Builds the Android app for co.swipelab.m3te with sx (unless --apk is given),
# repacks it as a Google Play Android App Bundle (.aab) via aapt2 and
# bundletool, and signs it with jarsigner when --keystore is given.
# Passwords may also be provided via M3TE_KEYSTORE_PASS and M3TE_KEY_PASS.
set -euo pipefail

usage() {
  sed -n '2,7p' "$0" >&2
  exit 2
}

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

sx="${SX:-sx}"
package_id="co.swipelab.m3te"
bundletool_version="1.17.2"
bundletool_url="https://github.com/google/bundletool/releases/download/${bundletool_version}/bundletool-all-${bundletool_version}.jar"

version=""
build=""
out=""
apk_in=""
keystore=""
store_pass=""
key_alias=""
key_pass=""

while [ $# -gt 0 ]; do
  case "$1" in
    --version) [ $# -ge 2 ] || usage; version="$2"; shift ;;
    --build) [ $# -ge 2 ] || usage; build="$2"; shift ;;
    --out) [ $# -ge 2 ] || usage; out="$2"; shift ;;
    --apk) [ $# -ge 2 ] || usage; apk_in="$2"; shift ;;
    --keystore) [ $# -ge 2 ] || usage; keystore="$2"; shift ;;
    --store-pass) [ $# -ge 2 ] || usage; store_pass="$2"; shift ;;
    --key-alias) [ $# -ge 2 ] || usage; key_alias="$2"; shift ;;
    --key-pass) [ $# -ge 2 ] || usage; key_pass="$2"; shift ;;
    -h|--help) usage ;;
    *) usage ;;
  esac
  shift
done

store_pass="${store_pass:-${M3TE_KEYSTORE_PASS:-}}"
key_pass="${key_pass:-${M3TE_KEY_PASS:-}}"

[ -n "$version" ] && [ -n "$build" ] && [ -n "$out" ] || usage

if [ -n "$keystore" ]; then
  keystore="$(abs_path "$keystore")"
  if [ ! -f "$keystore" ]; then
    echo "Keystore not found: $keystore" >&2
    exit 1
  fi
  if [ -z "$store_pass" ] || [ -z "$key_alias" ] || [ -z "$key_pass" ]; then
    echo "--keystore requires --key-alias and store/key passwords (--store-pass/--key-pass or M3TE_KEYSTORE_PASS/M3TE_KEY_PASS)." >&2
    exit 2
  fi
fi

out="$(abs_path "$out")"
if [ -n "$apk_in" ]; then
  apk_in="$(abs_path "$apk_in")"
fi
case "$sx" in
  */*) sx="$(abs_path "$sx")" ;;
esac

resolve_java() {
  # macOS ships /usr/bin/java stubs that exit non-zero when no JDK is active.
  if [ -n "${JAVA_HOME:-}" ] && "$JAVA_HOME/bin/java" -version >/dev/null 2>&1 && [ -x "$JAVA_HOME/bin/javac" ]; then
    export PATH="$JAVA_HOME/bin:$PATH"
    return 0
  fi
  if java -version >/dev/null 2>&1 && javac -version >/dev/null 2>&1; then
    return 0
  fi
  local cand
  for cand in \
    /opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home \
    /opt/homebrew/opt/openjdk@21 \
    /opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home \
    /opt/homebrew/opt/openjdk@17 \
    /opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home \
    /opt/homebrew/opt/openjdk \
    /usr/local/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home \
    /usr/local/opt/openjdk@21 \
    /usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home \
    /usr/local/opt/openjdk@17 \
    "$(/usr/libexec/java_home 2>/dev/null || true)"; do
    if [ -n "$cand" ] && [ -x "$cand/bin/java" ] && [ -x "$cand/bin/javac" ] && "$cand/bin/java" -version >/dev/null 2>&1; then
      export JAVA_HOME="$cand"
      export PATH="$JAVA_HOME/bin:$PATH"
      return 0
    fi
  done
  echo "No working JDK found. Install OpenJDK 17 or 21 or set JAVA_HOME." >&2
  exit 1
}

resolve_android_sdk() {
  local sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
  if [ -z "$sdk" ] || [ ! -d "$sdk" ]; then
    local cand
    for cand in "$HOME/Library/Android/sdk" "$HOME/Android/Sdk" "/opt/homebrew/share/android-commandlinetools"; do
      if [ -d "$cand" ]; then
        sdk="$cand"
        break
      fi
    done
  fi
  if [ -z "$sdk" ] || [ ! -d "$sdk" ]; then
    echo "Android SDK not found. Set ANDROID_HOME." >&2
    exit 1
  fi
  export ANDROID_HOME="$sdk"
  export ANDROID_SDK_ROOT="$sdk"

  if [ -z "${ANDROID_NDK_HOME:-}" ] || [ ! -d "${ANDROID_NDK_HOME:-}" ]; then
    local ndk=""
    if [ -d "$sdk/ndk" ]; then
      ndk="$(ls -1d "$sdk/ndk"/* 2>/dev/null | sort -V | tail -1 || true)"
    fi
    if [ -n "$ndk" ] && [ -d "$ndk" ]; then
      export ANDROID_NDK_HOME="$ndk"
    fi
  fi
}

find_aapt2() {
  local found=""
  if [ -d "$ANDROID_HOME/build-tools" ]; then
    found="$(ls -1 "$ANDROID_HOME/build-tools"/*/aapt2 2>/dev/null | sort -V | tail -1 || true)"
  fi
  if [ -z "$found" ] && command -v aapt2 >/dev/null 2>&1; then
    found="$(command -v aapt2)"
  fi
  if [ -z "$found" ] || [ ! -x "$found" ]; then
    echo "aapt2 not found under $ANDROID_HOME/build-tools or on PATH." >&2
    exit 1
  fi
  printf '%s' "$found"
}

find_android_jar() {
  if [ -f "$ANDROID_HOME/platforms/android-35/android.jar" ]; then
    printf '%s' "$ANDROID_HOME/platforms/android-35/android.jar"
    return 0
  fi
  local found=""
  if [ -d "$ANDROID_HOME/platforms" ]; then
    found="$(ls -1 "$ANDROID_HOME/platforms"/android-*/android.jar 2>/dev/null | sort -V | tail -1 || true)"
  fi
  if [ -z "$found" ] || [ ! -f "$found" ]; then
    echo "android.jar not found under $ANDROID_HOME/platforms." >&2
    exit 1
  fi
  printf '%s' "$found"
}

run_bundletool() {
  if command -v bundletool >/dev/null 2>&1; then
    bundletool "$@"
    return
  fi
  local cache_dir="${SAK_CACHE:-$HOME/.cache}"
  local jar="$cache_dir/bundletool-all-${bundletool_version}.jar"
  if [ ! -f "$jar" ]; then
    mkdir -p "$cache_dir"
    local tmp="$cache_dir/bundletool-all-${bundletool_version}.jar.tmp.$$"
    if ! curl -fsSL -o "$tmp" "$bundletool_url"; then
      rm -f "$tmp"
      return 1
    fi
    mv -f "$tmp" "$jar"
  fi
  java -Duser.home="$HOME" -jar "$jar" "$@"
}

resolve_java
resolve_android_sdk
aapt2="$(find_aapt2)"
android_jar="$(find_android_jar)"

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$root"
if [ -n "$apk_in" ]; then
  apk="$apk_in"
else
  if ! command -v "$sx" >/dev/null 2>&1 && [ ! -x "$sx" ]; then
    echo "sx binary not found: $sx" >&2
    exit 1
  fi
  "$sx" build --target aarch64-linux-android26 main.sx \
    --bundle-id "$package_id" \
    --app-version "$version" \
    --build-number "$build"
  apk="$root/sx-out/android/m3te.apk"
fi

if [ ! -f "$apk" ]; then
  echo "Android APK not found: $apk" >&2
  exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/apk" "$work/proto" "$work/res" "$work/module/manifest" "$work/module/dex" "$work/module/lib/arm64-v8a"
unzip -q "$apk" -d "$work/apk"

if [ ! -f "$work/apk/classes.dex" ]; then
  echo "classes.dex not found in $apk" >&2
  exit 1
fi
if [ ! -f "$work/apk/lib/arm64-v8a/libm3te.so" ]; then
  echo "lib/arm64-v8a/libm3te.so not found in $apk" >&2
  exit 1
fi

activity_class="$("$aapt2" dump xmltree "$apk" --file AndroidManifest.xml | python3 -c '
import re, sys
text = sys.stdin.read()
m = re.search(r"E: activity.*?android:name\([^)]*\)=\"([^\"]+)\"", text, re.S)
print(m.group(1) if m else "co.swipelab.m3te.SxApp")
')"

copied_mipmaps=0
for mipdir in "$work/apk"/res/mipmap-*; do
  if [ -d "$mipdir" ]; then
    cp -R "$mipdir" "$work/res/"
    copied_mipmaps=1
  fi
done
if [ "$copied_mipmaps" -eq 0 ]; then
  icon_src="$root/icons/AppIcon.png"
  if [ ! -f "$icon_src" ]; then
    echo "App icon not found: $icon_src" >&2
    exit 1
  fi
  mkdir -p "$work/res/mipmap-xxxhdpi"
  cp "$icon_src" "$work/res/mipmap-xxxhdpi/ic_launcher.png"
fi

cat > "$work/AndroidManifest.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android"
    package="${package_id}"
    android:versionCode="${build}"
    android:versionName="${version}">
    <uses-sdk android:minSdkVersion="26" android:targetSdkVersion="35" />
    <application
        android:label="M3te"
        android:icon="@mipmap/ic_launcher"
        android:hasCode="true"
        android:allowBackup="true"
        android:enableOnBackInvokedCallback="true">
        <activity
            android:name="${activity_class}"
            android:exported="true"
            android:label="M3te"
            android:launchMode="singleTask"
            android:theme="@android:style/Theme.DeviceDefault.NoActionBar"
            android:resizeableActivity="true"
            android:configChanges="orientation|keyboardHidden|keyboard|navigation|screenSize|smallestScreenSize|screenLayout|density|uiMode">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>
</manifest>
EOF

"$aapt2" compile --dir "$work/res" -o "$work/res.zip"
"$aapt2" link --proto-format \
  -I "$android_jar" \
  --manifest "$work/AndroidManifest.xml" \
  -R "$work/res.zip" \
  -o "$work/base-proto.apk"

unzip -q "$work/base-proto.apk" -d "$work/proto"

cp "$work/proto/AndroidManifest.xml" "$work/module/manifest/AndroidManifest.xml"
cp "$work/proto/resources.pb" "$work/module/resources.pb"
if [ -d "$work/proto/res" ]; then
  cp -R "$work/proto/res" "$work/module/res"
fi
cp "$work/apk/classes.dex" "$work/module/dex/classes.dex"
cp "$work/apk/lib/arm64-v8a/libm3te.so" "$work/module/lib/arm64-v8a/libm3te.so"
if [ -d "$work/apk/assets" ]; then
  cp -R "$work/apk/assets" "$work/module/assets"
fi

(cd "$work/module" && zip -qr "$work/base.zip" .)

mkdir -p "$(dirname "$out")"
rm -f "$out"
run_bundletool build-bundle --modules="$work/base.zip" --output="$out"

if [ -n "$keystore" ]; then
  M3TE_SIGN_STORE_PASS="$store_pass" \
  M3TE_SIGN_KEY_PASS="$key_pass" \
  jarsigner -J-Duser.home="$HOME" \
    -sigalg SHA256withRSA \
    -digestalg SHA-256 \
    -keystore "$keystore" \
    -storepass:env M3TE_SIGN_STORE_PASS \
    -keypass:env M3TE_SIGN_KEY_PASS \
    "$out" "$key_alias"
  jarsigner -J-Duser.home="$HOME" -verify "$out" >/dev/null
fi

run_bundletool validate --bundle="$out"
echo "Built $out: ${package_id} ${version} (${build})"
