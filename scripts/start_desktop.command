#!/usr/bin/env bash
# macOS 版桌面外壳启动，逻辑对齐原 scripts/start_desktop.cmd。
# 在后台启动 apps/desktop/app.py（pywebview 原生窗口），日志写入
# webdata/runtime/desktop.log 与 desktop.err.log；窗口关闭时由应用自行优雅退出。
# 双击后会保留终端窗口以便查看输出。
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

resolve_vigorsync_python() {
    local project_root="$1" candidate

    if [[ -n "${VIGORSYNC_PYTHON:-}" ]]; then
        if [[ ! -x "$VIGORSYNC_PYTHON" ]]; then
            echo "VIGORSYNC_PYTHON 不存在或不可执行: $VIGORSYNC_PYTHON" >&2
            return 1
        fi
        printf '%s\n' "$VIGORSYNC_PYTHON"
        return 0
    fi

    if [[ -x "$project_root/.venv/bin/python" ]]; then
        printf '%s\n' "$project_root/.venv/bin/python"
        return 0
    fi

    if [[ -n "${CONDA_PREFIX:-}" ]] &&
        [[ "$(basename "$CONDA_PREFIX")" == "VigorSync" ]] &&
        [[ -x "$CONDA_PREFIX/bin/python" ]]; then
        printf '%s\n' "$CONDA_PREFIX/bin/python"
        return 0
    fi

    for candidate in \
        "$HOME/miniconda3/envs/VigorSync/bin/python" \
        "$HOME/miniforge3/envs/VigorSync/bin/python" \
        "$HOME/anaconda3/envs/VigorSync/bin/python" \
        "/opt/miniconda3/envs/VigorSync/bin/python" \
        "/opt/anaconda3/envs/VigorSync/bin/python" \
        "/opt/homebrew/Caskroom/miniconda/base/envs/VigorSync/bin/python"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done

    echo "未找到 VigorSync Python 解释器。请创建 conda 环境（conda create -n VigorSync python=3.12），或设置 VIGORSYNC_PYTHON。" >&2
    return 1
}

pause_prompt() {
    if [[ -t 0 ]]; then
        echo
        read -n 1 -s -r -p "按任意键关闭窗口..."
        echo
    fi
}

PYTHON="$(resolve_vigorsync_python "$PROJECT_ROOT")" || {
    pause_prompt
    exit 1
}

RUNTIME_DIR="$PROJECT_ROOT/webdata/runtime"
mkdir -p "$RUNTIME_DIR"

cd "$PROJECT_ROOT" || exit 1
nohup "$PYTHON" apps/desktop/app.py \
    >>"$RUNTIME_DIR/desktop.log" 2>>"$RUNTIME_DIR/desktop.err.log" </dev/null &
desktop_pid=$!

echo "VigorSync 桌面外壳已启动 (PID $desktop_pid): http://127.0.0.1:8080"
echo "日志: $RUNTIME_DIR/desktop.log"
pause_prompt
