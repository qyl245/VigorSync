#!/usr/bin/env bash
# macOS 双击启动入口，逻辑对齐原 scripts/start_mirror.cmd。
# 双击后会在终端窗口执行，结束后保留窗口以便查看输出。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

VIGORSYNC_NO_PAUSE=1 "$SCRIPT_DIR/mirror-control.command" --action start "$@"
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
