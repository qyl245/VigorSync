#!/usr/bin/env bash
# macOS 版 Android 模拟器启动，逻辑对齐原 scripts/start_avd.ps1：
#   - 自动复用已运行的同名 AVD，否则启动并等待开机完成
#   - 可选同时启动后端服务、安装并拉起调试 APK
#
# 双击后在终端窗口执行；也可带参数调用：
#   ./scripts/start_avd.command [--avd 名称] [--list]
#                                [--start-services] [--install-app] [--timeout 秒]
# AVD 名称也可通过环境变量 VIGORSYNC_AVD 指定。

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ANDROID_PACKAGE="com.vigorsync.vigorsync_mobile"
APK_PATH="$PROJECT_ROOT/apps/mobile/build/app/outputs/flutter-apk/app-debug.apk"

pause_prompt() {
    if [[ -t 0 ]]; then
        echo
        read -n 1 -s -r -p "按任意键关闭窗口..."
        echo
    fi
}

trap pause_prompt EXIT

AVD_NAME="${VIGORSYNC_AVD:-}"
LIST_ONLY=0
START_SERVICES=0
INSTALL_APP=0
TIMEOUT_SECONDS=180

usage() {
    cat <<'EOF'
用法: ./scripts/start_avd.command [--avd 名称] [--list]
                                   [--start-services] [--install-app] [--timeout 秒]

  --avd 名称       指定 AVD；也可用环境变量 VIGORSYNC_AVD
  --list           仅列出可用 AVD
  --start-services 启动 AVD 后同时拉起 Core API / Live Engine / 镜端（不开浏览器）
  --install-app    安装并启动 apps/mobile 的调试 APK
  --timeout 秒     等待开机完成的超时，默认 180
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --avd)
            AVD_NAME="${2:-}"
            shift 2
            ;;
        --avd=*)
            AVD_NAME="${1#*=}"
            shift
            ;;
        --list)
            LIST_ONLY=1
            shift
            ;;
        --start-services)
            START_SERVICES=1
            shift
            ;;
        --install-app)
            INSTALL_APP=1
            shift
            ;;
        --timeout)
            TIMEOUT_SECONDS="${2:-180}"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT_SECONDS="${1#*=}"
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

resolve_android_sdk() {
    local root
    for root in \
        "${ANDROID_SDK_ROOT:-}" \
        "${ANDROID_HOME:-}" \
        "$HOME/Library/Android/sdk"; do
        [[ -n "$root" ]] || continue
        if [[ -x "$root/emulator/emulator" && -x "$root/platform-tools/adb" ]]; then
            printf '%s\n' "$root"
            return 0
        fi
    done
    echo "未找到 Android SDK。请设置 ANDROID_SDK_ROOT 或 ANDROID_HOME。" >&2
    return 1
}

SDK_ROOT="$(resolve_android_sdk)" || exit 1
EMULATOR="$SDK_ROOT/emulator/emulator"
ADB="$SDK_ROOT/platform-tools/adb"

"$ADB" start-server >/dev/null 2>&1

available_avds=()
while IFS= read -r name; do
    [[ -n "$name" ]] && available_avds+=("$name")
done < <("$EMULATOR" -list-avds 2>/dev/null)

if [[ "$LIST_ONLY" -eq 1 ]]; then
    if [[ "${#available_avds[@]}" -gt 0 ]]; then
        printf '%s\n' "${available_avds[@]}"
    fi
    exit 0
fi

if [[ "${#available_avds[@]}" -eq 0 ]]; then
    echo "没有已安装的 Android Virtual Device。" >&2
    exit 1
fi

if [[ -z "$AVD_NAME" ]]; then
    if [[ "${#available_avds[@]}" -eq 1 ]]; then
        AVD_NAME="${available_avds[0]}"
    else
        echo "存在多个 AVD，请用 --avd 指定或设置 VIGORSYNC_AVD：" >&2
        printf '  %s\n' "${available_avds[@]}" >&2
        exit 1
    fi
fi

avd_found=0
for name in "${available_avds[@]}"; do
    if [[ "$name" == "$AVD_NAME" ]]; then
        avd_found=1
        break
    fi
done
if [[ "$avd_found" -ne 1 ]]; then
    echo "未找到 AVD '$AVD_NAME'。可用: ${available_avds[*]}" >&2
    exit 1
fi

get_adb_serials() {
    "$ADB" devices 2>/dev/null |
        awk '$2 == "device" && $1 ~ /^emulator-[0-9]+$/ {print $1}'
}

get_running_avd_name() {
    local serial="$1"
    "$ADB" -s "$serial" emu avd name 2>/dev/null |
        tr -d '\r' |
        awk 'NF && $0 != "OK" {print; exit}'
}

find_running_avd() {
    local serial running
    while IFS= read -r serial; do
        [[ -n "$serial" ]] || continue
        running="$(get_running_avd_name "$serial")"
        if [[ "$running" == "$AVD_NAME" ]]; then
            printf '%s\n' "$serial"
            return 0
        fi
    done < <(get_adb_serials)
    return 1
}

wait_for_avd() {
    local emulator_pid="$1" deadline serial running boot_completed
    deadline=$(( $(date +%s) + TIMEOUT_SECONDS ))
    while (( $(date +%s) < deadline )); do
        while IFS= read -r serial; do
            [[ -n "$serial" ]] || continue
            running="$(get_running_avd_name "$serial")"
            [[ "$running" == "$AVD_NAME" ]] || continue
            boot_completed="$("$ADB" -s "$serial" shell getprop sys.boot_completed 2>/dev/null | tr -d '\r ')"
            if [[ "$boot_completed" == "1" ]]; then
                printf '%s\n' "$serial"
                return 0
            fi
        done < <(get_adb_serials)

        if [[ -n "$emulator_pid" ]] && ! kill -0 "$emulator_pid" 2>/dev/null; then
            echo "Android 模拟器在开机完成前退出（PID $emulator_pid）。" >&2
            return 1
        fi
        sleep 2
    done
    echo "等待 AVD '$AVD_NAME' 开机超时。" >&2
    return 1
}

serial="$(find_running_avd)" || serial=""
emulator_pid=""
if [[ -n "$serial" ]]; then
    echo "复用已运行的 AVD '$AVD_NAME'，设备 $serial。"
else
    echo "正在启动 AVD '$AVD_NAME'..."
    mkdir -p "$PROJECT_ROOT/webdata/runtime"
    nohup "$EMULATOR" -avd "$AVD_NAME" -netdelay none -netspeed full \
        >"$PROJECT_ROOT/webdata/runtime/emulator.log" 2>&1 &
    emulator_pid=$!
fi

serial="$(wait_for_avd "$emulator_pid")" || exit 1
"$ADB" -s "$serial" shell input keyevent 82 >/dev/null 2>&1

if [[ "$START_SERVICES" -eq 1 ]]; then
    VIGORSYNC_NO_PAUSE=1 "$SCRIPT_DIR/mirror-control.command" --action start --no-browser || exit 1
fi

if [[ "$INSTALL_APP" -eq 1 ]]; then
    if [[ ! -f "$APK_PATH" ]]; then
        echo "未找到调试 APK: $APK_PATH。请先执行 'flutter build apk --debug --no-pub'。" >&2
        exit 1
    fi
    echo "正在安装 $APK_PATH..."
    "$ADB" -s "$serial" install -r "$APK_PATH" || {
        echo "APK 安装失败。" >&2
        exit 1
    }
    "$ADB" -s "$serial" shell monkey -p "$ANDROID_PACKAGE" \
        -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1
fi

echo ""
echo "AVD 已就绪: $AVD_NAME ($serial)"
echo "模拟器访问 Core: http://10.0.2.2:8011"
echo "开发配对码: 482913"
echo "运行 Flutter: flutter run -d $serial"
