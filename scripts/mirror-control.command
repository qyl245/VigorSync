#!/usr/bin/env bash
# macOS 版 VigorSync 镜端启停核心脚本（逻辑对齐原 scripts/mirror-control.ps1）：
#   - 依次拉起 Offline Worker(8030) -> Core API(8011) -> Live Engine(8020) -> 镜端页面(8080)
#   - 已健康运行的服务直接复用；端口被占用但健康检查失败时报错退出
#   - 状态写入 webdata/runtime/mirror-state.json，日志同样放在 webdata/runtime
#   - 启动 Kiosk 浏览器（Chrome/Edge/Chromium/Brave）；找不到时退回系统默认浏览器
#
# 双击本文件等同于执行 start；也可在终端中带参数调用：
#   ./scripts/mirror-control.command --action start|stop|status
#   ./scripts/mirror-control.command --action start --no-browser --disable-offline-analysis
#
# 与 PowerShell 版本的 macOS 适配点：
#   - 进程与端口通过 ps / lsof 判断，停止时先 TERM 再按需 KILL
#   - 未设置 VIGORSYNC_CAMERA_INDEX 时默认使用 0（mac 内置摄像头），可用环境变量覆盖
#   - 直接双击运行时，结束后等待按键再关闭窗口（脚本间调用时自动跳过）

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

resolve_vigorsync_python() {
    local project_root="$1"

    if [[ -n "${VIGORSYNC_PYTHON:-}" ]]; then
        if [[ ! -x "$VIGORSYNC_PYTHON" ]]; then
            echo "VIGORSYNC_PYTHON 不存在或不可执行: $VIGORSYNC_PYTHON" >&2
            return 1
        fi
        printf '%s\n' "$VIGORSYNC_PYTHON"
        return 0
    fi

    local venv_python="$project_root/.venv/bin/python"
    if [[ -x "$venv_python" ]]; then
        printf '%s\n' "$venv_python"
        return 0
    fi

    if [[ -n "${CONDA_PREFIX:-}" ]] &&
        [[ "$(basename "$CONDA_PREFIX")" == "VigorSync" ]] &&
        [[ -x "$CONDA_PREFIX/bin/python" ]]; then
        printf '%s\n' "$CONDA_PREFIX/bin/python"
        return 0
    fi

    local conda_base=""
    if command -v conda >/dev/null 2>&1; then
        conda_base="$(conda info --base 2>/dev/null | head -n 1)"
        if [[ -n "$conda_base" ]] && [[ -x "$conda_base/envs/VigorSync/bin/python" ]]; then
            printf '%s\n' "$conda_base/envs/VigorSync/bin/python"
            return 0
        fi
    fi

    local candidate
    for candidate in \
        "$HOME/miniconda3" \
        "$HOME/miniforge3" \
        "$HOME/anaconda3" \
        "/opt/miniconda3" \
        "/opt/anaconda3" \
        "/opt/homebrew/Caskroom/miniconda/base"; do
        if [[ -x "$candidate/envs/VigorSync/bin/python" ]]; then
            printf '%s\n' "$candidate/envs/VigorSync/bin/python"
            return 0
        fi
    done

    echo "未找到 VigorSync Python 解释器。请创建 conda 环境（conda create -n VigorSync python=3.12），或设置 VIGORSYNC_PYTHON。" >&2
    return 1
}

pause_prompt() {
    [[ "${VIGORSYNC_NO_PAUSE:-0}" == "1" ]] && return 0
    [[ -t 0 ]] || return 0
    echo
    read -n 1 -s -r -p "按任意键关闭窗口..."
    echo
}

trap pause_prompt EXIT

usage() {
    cat <<'EOF'
用法: ./scripts/mirror-control.command [--action start|stop|status]
                                        [--no-browser] [--windowed] [--disable-offline-analysis]

  --action start   启动 Offline Worker / Core API / Live Engine / 镜端页面（默认）
  --action stop    停止由本脚本启动的服务和浏览器
  --action status  查看端口占用与各服务健康状态
  --no-browser     只启动服务，不打开浏览器
  --windowed       用普通应用窗口代替 Kiosk 全屏
  --disable-offline-analysis  不启动 Offline Worker，训练结束后跳过离线分析
EOF
}

ACTION="start"
NO_BROWSER=0
WINDOWED=0
DISABLE_OFFLINE_ANALYSIS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --action)
            ACTION="${2:-}"
            shift 2
            ;;
        --action=*)
            ACTION="${1#*=}"
            shift
            ;;
        --no-browser)
            NO_BROWSER=1
            shift
            ;;
        --windowed)
            WINDOWED=1
            shift
            ;;
        --disable-offline-analysis)
            DISABLE_OFFLINE_ANALYSIS=1
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "未知参数: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$ACTION" in
    start | stop | status) ;;
    *)
        echo "未知动作: $ACTION" >&2
        usage >&2
        exit 2
        ;;
esac

RUNTIME_DIR="$PROJECT_ROOT/webdata/runtime"
STATE_PATH="$RUNTIME_DIR/mirror-state.json"
LIVE_LOG="$RUNTIME_DIR/live-engine.log"
LIVE_ERR="$RUNTIME_DIR/live-engine.err.log"
CORE_LOG="$RUNTIME_DIR/core-api.log"
CORE_ERR="$RUNTIME_DIR/core-api.err.log"
OFFLINE_LOG="$RUNTIME_DIR/offline-worker.log"
OFFLINE_ERR="$RUNTIME_DIR/offline-worker.err.log"
MIRROR_LOG="$RUNTIME_DIR/mirror.log"
MIRROR_ERR="$RUNTIME_DIR/mirror.err.log"
BROWSER_PROFILE="$RUNTIME_DIR/browser-profile"

MIRROR_URL="http://127.0.0.1:8080"
LIVE_HEALTH="http://127.0.0.1:8020/api/v1/health"
CORE_HEALTH="http://127.0.0.1:8011/api/v1/health"
OFFLINE_HEALTH="http://127.0.0.1:8030/api/v1/health"
OFFLINE_TOKEN="vigorsync-offline-dev"

http_ok() {
    curl -fsS -o /dev/null --max-time 2 "$1" >/dev/null 2>&1
}

wait_http_ok() {
    local url="$1" timeout="${2:-25}" deadline
    deadline=$(( $(date +%s) + timeout ))
    while (( $(date +%s) < deadline )); do
        if http_ok "$url"; then
            return 0
        fi
        sleep 0.25
    done
    return 1
}

port_owner() {
    lsof -nP -tiTCP:"$1" -sTCP:LISTEN 2>/dev/null | head -n 1
}

state_valid() {
    [[ -f "$STATE_PATH" ]] || return 1
    if [[ -n "${PYTHON:-}" ]]; then
        "$PYTHON" -c 'import json,sys; json.load(open(sys.argv[1], encoding="utf-8"))' \
            "$STATE_PATH" >/dev/null 2>&1
        return
    fi
    [[ -s "$STATE_PATH" ]]
}

read_state_field() {
    [[ -f "$STATE_PATH" ]] || return 0
    if [[ -n "${PYTHON:-}" ]]; then
        "$PYTHON" - "$STATE_PATH" "$1" <<'PY' 2>/dev/null
import json
import sys

try:
    with open(sys.argv[1], encoding="utf-8") as handle:
        data = json.load(handle)
except Exception:
    data = {}

value = data.get(sys.argv[2])
if value is None:
    value = ""
if isinstance(value, bool):
    value = "true" if value else "false"
print(value)
PY
        return
    fi
    # 没有可用的 Python 解释器时，按本脚本写入的单层 JSON 降级读取
    local value
    value="$(sed -n "s/.*\"$1\"[[:space:]]*:[[:space:]]*\"\{0,1\}\([^\",}]*\)\"\{0,1\}.*/\1/p" \
        "$STATE_PATH" | head -n 1)"
    [[ "$value" == "null" ]] && value=""
    printf '%s\n' "$value"
    return 0
}

write_state() {
    local started_at="$1" live_pid="$2" mirror_pid="$3" core_pid="$4" \
        offline_pid="$5" analysis_enabled="$6" profile="$7"
    "$PYTHON" - "$STATE_PATH" "$started_at" "$live_pid" "$mirror_pid" \
        "$core_pid" "$offline_pid" "$analysis_enabled" "$profile" <<'PY'
import json
import sys

path, started_at, live_pid, mirror_pid, core_pid, offline_pid, enabled, profile = sys.argv[1:9]


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


state = {
    "startedAt": started_at or None,
    "livePid": as_int(live_pid),
    "mirrorPid": as_int(mirror_pid),
    "corePid": as_int(core_pid),
    "offlinePid": as_int(offline_pid),
    "offlineAnalysisEnabled": enabled == "1",
    "browserProfile": profile,
}
with open(path, "w", encoding="utf-8") as handle:
    json.dump(state, handle, ensure_ascii=False)
    handle.write("\n")
PY
}

test_exact_process() {
    local pid="$1" expected="$2" command_line
    [[ -n "$pid" && "$pid" != "0" ]] || return 1
    command_line="$(ps -p "$pid" -o command= 2>/dev/null)" || return 1
    [[ -n "$command_line" ]] || return 1
    [[ -z "$expected" || "$command_line" == *"$expected"* ]]
}

stop_exact_process() {
    local pid="$1" expected="$2" command_line attempt
    [[ -n "$pid" && "$pid" != "0" ]] || return 0
    command_line="$(ps -p "$pid" -o command= 2>/dev/null)" || return 0
    [[ -n "$command_line" ]] || return 0
    if [[ -n "$expected" && "$command_line" != *"$expected"* ]]; then
        echo "PID $pid 已不再匹配 $expected，跳过。" >&2
        return 0
    fi
    kill "$pid" 2>/dev/null || return 0
    for attempt in 1 2 3 4 5 6; do
        ps -p "$pid" >/dev/null 2>&1 || return 0
        sleep 0.5
    done
    kill -9 "$pid" 2>/dev/null || true
}

browser_profile_pids() {
    local profile="$1" pid cmd
    ps -axo pid=,command= | while read -r pid cmd; do
        case "$cmd" in
            *"$profile"*)
                case "$cmd" in
                    *"Google Chrome"* | *"Microsoft Edge"* | *"Chromium"* | *"Brave Browser"*)
                        printf '%s\n' "$pid"
                        ;;
                esac
                ;;
        esac
    done
}

stop_browser_profile() {
    local profile="$1" pids attempt
    [[ -n "$profile" ]] || return 0
    pids="$(browser_profile_pids "$profile")"
    [[ -n "$pids" ]] || return 0

    printf '%s\n' "$pids" | while read -r pid; do
        kill "$pid" 2>/dev/null || true
    done
    for attempt in 1 2 3 4 5 6; do
        pids="$(browser_profile_pids "$profile")"
        [[ -n "$pids" ]] || return 0
        sleep 0.5
    done
    # 3 秒内未退出的浏览器进程再强制结束，避免长期占用 profile 目录
    printf '%s\n' "$pids" | while read -r pid; do
        kill -9 "$pid" 2>/dev/null || true
    done
}

stop_managed_mirror() {
    if ! state_valid; then
        echo "未找到由脚本管理的镜端会话。"
        return 0
    fi

    stop_browser_profile "$(read_state_field browserProfile)"
    stop_exact_process "$(read_state_field mirrorPid)" "apps/mirror/server.py"
    stop_exact_process "$(read_state_field livePid)" "vigorsync_live"
    stop_exact_process "$(read_state_field offlinePid)" "vigorsync_offline"
    stop_exact_process "$(read_state_field corePid)" "vigorsync_core"

    rm -f "$STATE_PATH"
    echo "VigorSync 镜端已停止。"
}

show_status() {
    local managed="false" analysis="null"
    if state_valid; then
        managed="true"
        analysis="$(read_state_field offlineAnalysisEnabled)"
        [[ -n "$analysis" ]] || analysis="null"
    fi

    printf '%-28s %s\n' "managed" "$managed"
    printf '%-28s %s\n' "live_port_owner" "$(port_owner 8020)"
    printf '%-28s %s\n' "mirror_port_owner" "$(port_owner 8080)"
    printf '%-28s %s\n' "core_port_owner" "$(port_owner 8011)"
    printf '%-28s %s\n' "live_ready" "$(http_ok "$LIVE_HEALTH" && echo True || echo False)"
    printf '%-28s %s\n' "offline_ready" "$(http_ok "$OFFLINE_HEALTH" && echo True || echo False)"
    printf '%-28s %s\n' "offline_analysis_enabled" "$analysis"
    printf '%-28s %s\n' "mirror_ready" "$(http_ok "$MIRROR_URL" && echo True || echo False)"
    printf '%-28s %s\n' "core_ready" "$(http_ok "$CORE_HEALTH" && echo True || echo False)"
    printf '%-28s %s\n' "url" "$MIRROR_URL"
}

find_browser() {
    local candidate
    for candidate in \
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge" \
        "/Applications/Chromium.app/Contents/MacOS/Chromium" \
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"; do
        if [[ -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return 0
        fi
    done
    return 1
}

if [[ "$ACTION" == "stop" ]]; then
    # stop/status 不依赖可用的 Python：解释器缺失时降级读取状态文件
    PYTHON="$(resolve_vigorsync_python "$PROJECT_ROOT" 2>/dev/null)" || PYTHON=""
    stop_managed_mirror
    exit 0
fi

if [[ "$ACTION" == "status" ]]; then
    PYTHON="$(resolve_vigorsync_python "$PROJECT_ROOT" 2>/dev/null)" || PYTHON=""
    show_status
    exit 0
fi

PYTHON="$(resolve_vigorsync_python "$PROJECT_ROOT")" || exit 1

mkdir -p "$RUNTIME_DIR" "$BROWSER_PROFILE"

started_live=""
started_mirror=""
started_core=""
started_offline=""
live_pid=""
mirror_pid=""
core_pid=""
offline_pid=""

cleanup_started() {
    if [[ -n "$started_mirror" ]]; then
        stop_exact_process "$(port_owner 8080)" "apps/mirror/server.py"
    fi
    if [[ -n "$started_live" ]]; then
        stop_exact_process "$(port_owner 8020)" "vigorsync_live"
    fi
    if [[ -n "$started_offline" ]]; then
        stop_exact_process "$(port_owner 8030)" "vigorsync_offline"
    fi
    if [[ -n "$started_core" ]]; then
        stop_exact_process "$(port_owner 8011)" "vigorsync_core"
    fi
}

die() {
    echo "$*" >&2
    cleanup_started
    exit 1
}

# Offline Worker
if [[ "$DISABLE_OFFLINE_ANALYSIS" -eq 0 ]] && ! http_ok "$OFFLINE_HEALTH"; then
    if [[ -n "$(port_owner 8030)" ]]; then
        die "端口 8030 已被占用，但 Offline Worker 健康检查失败。"
    fi
    started_offline=1
    (
        cd "$PROJECT_ROOT" || exit 1
        exec nohup env \
            PYTHONPATH="$PROJECT_ROOT/services/offline-worker/src" \
            VIGORYSYNC_SESSION_ROOT="$PROJECT_ROOT/webdata/sessions" \
            VLS_WEBDATA_ROOT="$PROJECT_ROOT/webdata/offline" \
            VIGORYSYNC_OFFLINE_INTERNAL_TOKEN="$OFFLINE_TOKEN" \
            "$PYTHON" -m vigorsync_offline
    ) >"$OFFLINE_LOG" 2>"$OFFLINE_ERR" </dev/null &
    offline_pid=$!
    wait_http_ok "$OFFLINE_HEALTH" 25 || die "Offline Worker 未就绪，请查看 $OFFLINE_ERR"
    offline_pid="$(port_owner 8030)"
fi

# Core API
analysis_flag=0
[[ "$DISABLE_OFFLINE_ANALYSIS" -eq 0 ]] && analysis_flag=1
if ! http_ok "$CORE_HEALTH"; then
    if [[ -n "$(port_owner 8011)" ]]; then
        die "端口 8011 已被占用，但 Core API 健康检查失败。"
    fi
    started_core=1
    (
        cd "$PROJECT_ROOT" || exit 1
        exec nohup env \
            PYTHONPATH="$PROJECT_ROOT/services/core-api/src" \
            VIGORYSYNC_OFFLINE_URL="http://127.0.0.1:8030" \
            VIGORYSYNC_OFFLINE_INTERNAL_TOKEN="$OFFLINE_TOKEN" \
            VIGORYSYNC_OFFLINE_DATA_ROOT="$PROJECT_ROOT/webdata/offline" \
            VIGORYSYNC_OFFLINE_ANALYSIS_ENABLED="$analysis_flag" \
            "$PYTHON" -m vigorsync_core
    ) >"$CORE_LOG" 2>"$CORE_ERR" </dev/null &
    core_pid=$!
    wait_http_ok "$CORE_HEALTH" 25 || die "Core API 未就绪，请查看 $CORE_ERR"
    core_pid="$(port_owner 8011)"
else
    core_pid="$(port_owner 8011)"
fi

# Live Engine
if ! http_ok "$LIVE_HEALTH"; then
    if [[ -n "$(port_owner 8020)" ]]; then
        die "端口 8020 已被占用，但 Live Engine 健康检查失败。"
    fi
    started_live=1
    (
        cd "$PROJECT_ROOT" || exit 1
        exec nohup env \
            PYTHONPATH="$PROJECT_ROOT/services/live-engine/src:$PROJECT_ROOT/services/core-api/src" \
            VIGORSYNC_CORE_URL="http://127.0.0.1:8011" \
            VIGORSYNC_CAMERA_INDEX="${VIGORSYNC_CAMERA_INDEX:-0}" \
            "$PYTHON" -m vigorsync_live
    ) >"$LIVE_LOG" 2>"$LIVE_ERR" </dev/null &
    live_pid=$!
    wait_http_ok "$LIVE_HEALTH" 25 || die "Live Engine 未就绪，请查看 $LIVE_ERR"
    live_pid="$(port_owner 8020)"
else
    live_pid="$(port_owner 8020)"
fi

# 镜端页面
if ! http_ok "$MIRROR_URL"; then
    if [[ -n "$(port_owner 8080)" ]]; then
        die "端口 8080 已被占用，但镜端页面不可访问。"
    fi
    started_mirror=1
    (
        cd "$PROJECT_ROOT" || exit 1
        exec nohup "$PYTHON" apps/mirror/server.py
    ) >"$MIRROR_LOG" 2>"$MIRROR_ERR" </dev/null &
    mirror_pid=$!
    wait_http_ok "$MIRROR_URL" 25 || die "镜端页面未就绪，请查看 $MIRROR_ERR"
    mirror_pid="$(port_owner 8080)"
else
    mirror_pid="$(port_owner 8080)"
fi

started_at="$("$PYTHON" -c 'from datetime import datetime; print(datetime.now().astimezone().isoformat())')"
write_state "$started_at" "$live_pid" "$mirror_pid" "$core_pid" "$offline_pid" \
    "$analysis_flag" "$BROWSER_PROFILE"

if [[ "$NO_BROWSER" -eq 0 ]]; then
    browser="$(find_browser)" || browser=""
    if [[ -z "$browser" ]]; then
        echo "未找到 Chrome/Edge/Chromium/Brave，改用系统默认浏览器打开 $MIRROR_URL" >&2
        open "$MIRROR_URL" >/dev/null 2>&1 &
    else
        browser_args=(
            "--user-data-dir=$BROWSER_PROFILE"
            --no-first-run
            --no-default-browser-check
        )
        if [[ "$WINDOWED" -eq 1 ]]; then
            # --app 自带地址，再追加位置参数会多开一个普通窗口
            browser_args=("--app=$MIRROR_URL" "${browser_args[@]}")
        else
            browser_args=(--kiosk "${browser_args[@]}" "$MIRROR_URL")
        fi
        nohup "$browser" "${browser_args[@]}" >/dev/null 2>&1 &
    fi
fi

echo "VigorSync 镜端已启动: $MIRROR_URL"
echo "日志目录: $RUNTIME_DIR"
