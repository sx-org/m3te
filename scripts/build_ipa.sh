#!/usr/bin/env bash
# Usage: scripts/build_ipa.sh --identity <id> --profile <.mobileprovision> --version <x.y.z> --build <n> --out <path.ipa>
#
# Builds the iOS release binary for co.swipelab.m3te with sx, signs the app
# bundle with <identity> and <profile>, zips Payload/ into <path.ipa>, and
# verifies Info.plist inside the IPA.
set -euo pipefail

usage() {
  sed -n '2,6p' "$0" >&2
  exit 2
}

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

sx="${SX:-sx}"
bundle_id="co.swipelab.m3te"
identity=""
profile=""
version=""
build=""
out=""

while [ $# -gt 0 ]; do
  case "$1" in
    --identity) [ $# -ge 2 ] || usage; identity="$2"; shift ;;
    --profile) [ $# -ge 2 ] || usage; profile="$2"; shift ;;
    --version) [ $# -ge 2 ] || usage; version="$2"; shift ;;
    --build) [ $# -ge 2 ] || usage; build="$2"; shift ;;
    --out) [ $# -ge 2 ] || usage; out="$2"; shift ;;
    -h|--help) usage ;;
    *) usage ;;
  esac
  shift
done

[ -n "$identity" ] && [ -n "$profile" ] && [ -n "$version" ] && [ -n "$build" ] && [ -n "$out" ] || usage

profile="$(abs_path "$profile")"
out="$(abs_path "$out")"
case "$sx" in
  */*) sx="$(abs_path "$sx")" ;;
esac

if [ ! -f "$profile" ]; then
  echo "Provisioning profile not found: $profile" >&2
  exit 1
fi

if ! command -v "$sx" >/dev/null 2>&1 && [ ! -x "$sx" ]; then
  echo "sx binary not found: $sx" >&2
  exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/Payload"
# Remove any prior local bundle so only this build's output can be packaged.
rm -rf "$root/sx-out/ios/M3te.app"

cd "$root"
env -u M3TE_CODESIGN_IDENTITY -u M3TE_PROVISIONING_PROFILE \
  "$sx" build --target ios main.sx \
  -o "$work/M3te" \
  --bundle "$work/Payload/M3te.app" \
  --bundle-id "$bundle_id" \
  --app-version "$version" \
  --build-number "$build" \
  --codesign-identity "$identity" \
  --provisioning-profile "$profile"

# build.sx sets opts.bundlePath to sx-out/ios/M3te.app; sx honors @run fields over CLI flags.
if [ ! -d "$work/Payload/M3te.app" ] && [ -d "$root/sx-out/ios/M3te.app" ]; then
  ditto "$root/sx-out/ios/M3te.app" "$work/Payload/M3te.app"
fi

if [ ! -d "$work/Payload/M3te.app" ]; then
  echo "Signed app bundle not found after sx build." >&2
  exit 1
fi

mkdir -p "$(dirname "$out")"
rm -f "$out"
(cd "$work" && zip -qry "$out" Payload)

python3 - "$out" "$bundle_id" "$version" "$build" <<'PY'
import plistlib
import re
import sys
import zipfile

ipa_path, want_id, want_version, want_build = sys.argv[1:5]
with zipfile.ZipFile(ipa_path) as archive:
    matches = [n for n in archive.namelist() if re.fullmatch(r'Payload/[^/]+\.app/Info\.plist', n)]
    if not matches:
        sys.exit(f'{ipa_path} contains no Payload/*.app/Info.plist.')
    info = plistlib.loads(archive.read(matches[0]))

got = (
    info.get('CFBundleIdentifier'),
    info.get('CFBundleShortVersionString'),
    info.get('CFBundleVersion'),
)
want = (want_id, want_version, want_build)
if got != want:
    sys.exit(f'{ipa_path} Info.plist has {got}, expected {want}.')
print(f'Verified {ipa_path}: {got[0]} {got[1]} ({got[2]})')
PY
