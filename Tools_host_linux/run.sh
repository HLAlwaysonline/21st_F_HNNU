#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/2k301-vision-host/packages"

if [[ ! -d "$PACKAGE_DIR/PySide6" || ! -d "$PACKAGE_DIR/cv2" ]]; then
    echo "请先运行 $APP_DIR/install.sh 安装图形库。" >&2
    exit 1
fi

export PYTHONPATH="$PACKAGE_DIR${PYTHONPATH:+:$PYTHONPATH}"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/vision-host"
mkdir -p "$STATE_DIR"
LOG_FILE="$STATE_DIR/app.log"
if [[ -f "$LOG_FILE" ]] && (( $(stat -c %s "$LOG_FILE") > 2097152 )); then
    mv -f "$LOG_FILE" "$STATE_DIR/app.previous.log"
fi
printf '\n[%s] 启动视觉调试上位机\n' "$(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG_FILE"
if PYTHONFAULTHANDLER=1 python3 "$APP_DIR/app.py" "$@" >> "$LOG_FILE" 2>&1; then
    exit 0
else
    exit_status=$?
    printf '[%s] 程序异常退出，退出码 %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$exit_status" >> "$LOG_FILE"
    exit "$exit_status"
fi
