#!/usr/bin/env bash
# Launch authentic Icy Tower v1.5.1 (icytower15.exe) inside Xvfb + openbox + Wine/box64
# and drive it live with compiled NoGD weights (CompiledNetwork) — zero Python decision code.
set -euo pipefail

export WINE=/workspace/experiments/icy_tower/local/real_game/wine-wow64/bin/wine
export WINEPREFIX=/tmp/wp
export WINEDEBUG=-all
export DISPLAY=:99

# Fast-restore pre-initialized Wine prefix (GDI renderer pre-configured) on container-local tmpfs
rm -rf /tmp/wp
if [ -f /workspace/experiments/icy_tower/local/real_game/wp_template.tar ]; then
    tar -xf /workspace/experiments/icy_tower/local/real_game/wp_template.tar -C /tmp
else
    box64 "$WINE" wineboot -u >/tmp/wb.log 2>&1 || true
    box64 "$WINE" reg add "HKCU\\Software\\Wine\\Direct3D" /v renderer /t REG_SZ /d gdi /f >/dev/null 2>&1 || true
    box64 "$WINE" reg add "HKCU\\Software\\Wine\\DirectDraw" /v Renderer /t REG_SZ /d gdi /f >/dev/null 2>&1 || true
fi

Xvfb :99 -screen 0 640x480x24 -ac >/tmp/xvfb.log 2>&1 &
sleep 0.6
openbox >/tmp/ob.log 2>&1 &
sleep 0.3

cd /workspace/experiments/icy_tower/local/real_game/it15
box64 "$WINE" explorer /desktop=icy,640x480 icytower15.exe >/tmp/it.log 2>&1 &

cd /workspace
exec python3 -m experiments.icy_tower.real.driver "$@"
