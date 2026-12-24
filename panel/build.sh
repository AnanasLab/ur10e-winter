#!/bin/bash
set -eu
cd "$(dirname "$0")"
dest="${1:-$PWD/../build}/Sorbonne Winter.app/Contents"
mkdir -p "$dest/MacOS" "$PWD/../.swift-cache"
cat > "$dest/Info.plist" <<'XML'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Sorbonne Winter</string>
<key>CFBundleIdentifier</key><string>local.sorbonne.winter</string>
<key>CFBundleExecutable</key><string>Winter</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>2.0</string>
<key>CFBundleVersion</key><string>2</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
XML
swiftc -swift-version 5 -module-cache-path "$PWD/../.swift-cache" -O -framework AppKit main.swift -o "$dest/MacOS/Winter"
codesign --force --sign - "$dest/.."
