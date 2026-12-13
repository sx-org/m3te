#!/usr/bin/env bash
# SX signs the initial bundle before we can add SDL.
set -euo pipefail

app="${1:?Pass the path to M3te.app.}"
contents="$app/Contents"
binary="$contents/MacOS/M3te"
lib="$(otool -L "$binary" | awk '/^[[:space:]]*\/.*\/libSDL3[.].*dylib / {print $1}')"
if [[ ! -f "$lib" ]]; then
    echo "Cannot locate the linked SDL3 library." >&2
    exit 1
fi

frameworks="$contents/Frameworks"
name="$(basename "$lib")"
mkdir -p "$frameworks"
install -m 755 "$lib" "$frameworks/$name"
cp "$(dirname "$lib")/../LICENSE.txt" "$contents/Resources/SDL3-LICENSE.txt"
install_name_tool -id "@rpath/$name" "$frameworks/$name"
install_name_tool -change "$lib" "@executable_path/../Frameworks/$name" "$binary"
plutil -replace LSApplicationCategoryType -string public.app-category.puzzle-games "$contents/Info.plist"
codesign --force --sign - "$frameworks/$name"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
