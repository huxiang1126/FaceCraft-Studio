#!/bin/bash
# Builds 换脸工坊.app around this checkout. It stays linked to this folder, so code changes need no rebuild.
#   packaging/mac/build_app.sh /path/to/venv/bin/python [output folder, default /Applications]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDIO="$(cd "$HERE/../.." && pwd)"
PY="${1:?give the Python that runs app.py}"
OUT="${2:-/Applications}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
APP="$WORK/换脸工坊.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$WORK/icon.iconset"

QT_QPA_PLATFORM=offscreen "$PY" "$HERE/icon.py" "$WORK/icon.png"
for s in 16 32 128 256 512; do
  sips -z $s $s "$WORK/icon.png" --out "$WORK/icon.iconset/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$WORK/icon.png" --out "$WORK/icon.iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$WORK/icon.iconset" -o "$APP/Contents/Resources/icon.icns"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>换脸工坊</string>
<key>CFBundleDisplayName</key><string>换脸工坊</string>
<key>CFBundleIdentifier</key><string>io.github.facecraft-studio</string>
<key>CFBundleExecutable</key><string>FaceCraftStudio</string>
<key>CFBundleIconFile</key><string>icon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>3.0</string>
<key>CFBundleVersion</key><string>3</string>
<key>CFBundleDevelopmentRegion</key><string>zh_CN</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>LSApplicationCategoryType</key><string>public.app-category.video</string>
<key>LSMultipleInstancesProhibited</key><true/>
<key>NSHighResolutionCapable</key><true/>
<key>NSCameraUsageDescription</key><string>实时换脸要用摄像头，画面只在这台 Mac 上处理，不上传。</string>
<key>NSMicrophoneUsageDescription</key><string>录视频和录目标声音要用麦克风，声音只在这台 Mac 上处理，不上传。</string>
<key>NSRemovableVolumesUsageDescription</key><string>软件和模型放在这块硬盘上。</string>
</dict></plist>
PLIST

read -r INC LIB VER < <("$PY" -c "import sysconfig as s;print(s.get_path('include'), s.get_config_var('PYTHONFRAMEWORKPREFIX') or s.get_config_var('LIBDIR'), s.get_config_var('VERSION'))")
clang -O2 -Wall -o "$APP/Contents/MacOS/FaceCraftStudio" "$HERE/launcher.c" -I"$INC" \
  -DSTUDIO_DIR="\"$STUDIO\"" -DVENV_PYTHON="\"$PY\"" -framework CoreFoundation \
  "$LIB/Python.framework/Versions/$VER/Python"
plutil -lint "$APP/Contents/Info.plist" >/dev/null
codesign --force --sign - "$APP"
mkdir -p "$OUT"
rm -rf "$OUT/换脸工坊.app"
ditto "$APP" "$OUT/换脸工坊.app"
echo "$OUT/换脸工坊.app"
