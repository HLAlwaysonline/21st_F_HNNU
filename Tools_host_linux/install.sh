#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/2k301-vision-host/packages"

mkdir -p "$PACKAGE_DIR"
python3 -m pip install --disable-pip-version-check --target "$PACKAGE_DIR" -r "$APP_DIR/requirements.txt"
echo "安装完成。运行：$APP_DIR/run.sh"
