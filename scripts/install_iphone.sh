#!/usr/bin/env bash
# usage: install_iphone.sh --device <name|udid> --identity <codesigning identity> --profile <.mobileprovision>
#
# Builds m3te for a physical iPhone, signs it with <identity> and <profile>,
# installs it on <device>, and launches it.
set -euo pipefail

usage() { sed -n '2,5p' "$0" >&2; exit 2; }

abs_path() {
  python3 -c 'import os, sys; print(os.path.abspath(os.path.expanduser(sys.argv[1])))' "$1"
}

sx="${SX:-sx}"
bundle_id="co.swipelab.m3te"
device=""
identity=""
profile=""
while [ $# -gt 0 ]; do
  case "$1" in
    --device) [ $# -ge 2 ] || usage; device="$2"; shift ;;
    --identity) [ $# -ge 2 ] || usage; identity="$2"; shift ;;
    --profile) [ $# -ge 2 ] || usage; profile="$2"; shift ;;
    -h|--help) usage ;;
    *) usage ;;
  esac
  shift
done
[ -n "$device" ] && [ -n "$identity" ] && [ -n "$profile" ] || usage

profile="$(abs_path "$profile")"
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
cd "$root"

M3TE_CODESIGN_IDENTITY="$identity" \
M3TE_PROVISIONING_PROFILE="$profile" \
  "$sx" build --target ios main.sx \
    --bundle-id "$bundle_id" \
    --codesign-identity "$identity" \
    --provisioning-profile "$profile"

xcrun devicectl device install app --device "$device" sx-out/ios/M3te.app
xcrun devicectl device process launch --terminate-existing --device "$device" "$bundle_id"
