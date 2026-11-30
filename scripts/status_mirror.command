#!/usr/bin/env bash
# macOS 双击状态查询入口，逻辑对齐原 scripts/status_mirror.cmd。
# 双击后会在终端窗口执行，并保留窗口以便查看状态。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VIGORSYNC_NO_PAUSE=1 "$SCRIPT_DIR/mirror-control.command" --action status "$@"
status=$?
echo
if [[ $status -ne 0 ]]; then
    echo "执行失败，退出码 $status。"
fi
if [[ -t 0 ]]; then
    read -n 1 -s -r -p "按任意键关闭窗口..."
    echo
fi
exit $status
