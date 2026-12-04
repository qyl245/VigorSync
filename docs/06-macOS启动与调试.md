# macOS 启动与调试

本页对应 `scripts/*.command`，用于在 macOS 上启动、查看和停止 VigorSync 镜端链路。脚本逻辑与
[mirror-control.ps1](../scripts/mirror-control.ps1) 一一对齐，Windows 侧用法见
[README M1 本机运行](../README.md#m1-本机运行) 与 [Windows 迷你主机移植方案](06-Windows迷你主机移植方案.md)。

## 脚本清单

| 脚本 | 对应 Windows 脚本 | 作用 |
| --- | --- | --- |
| `scripts/mirror-control.command` | `mirror-control.ps1` | 启停核心，支持 `--action start\|stop\|status` |
| `scripts/start_mirror.command` | `start_mirror.cmd` | 双击启动，结束后保留终端窗口 |
| `scripts/stop_mirror.command` | `stop_mirror.cmd` | 双击停止 |
| `scripts/status_mirror.command` | `status_mirror.cmd` | 双击查看状态 |
| `scripts/start_desktop.command` | `start_desktop.cmd` | 启动 pywebview 桌面外壳 |
| `scripts/start_avd.command` | `start_avd.ps1` | 复用或启动 Android 模拟器 |

从压缩包或 Windows 拷贝过来后如果双击无反应，先补执行位：

```bash
chmod +x scripts/*.command
```

## 前置条件

- Python 3.12：项目内 `.venv`、conda 环境 `VigorSync`，或用 `VIGORYSYNC_PYTHON` 指定解释器
- Chrome / Edge / Chromium / Brave 任一，用于 Kiosk 全屏打开镜端；找不到时退回系统默认浏览器
- 可选：Android SDK（`ANDROID_SDK_ROOT` 或 `~/Library/Android/sdk`），仅启动 AVD 时需要

## 启动与停止

双击 `scripts/start_mirror.command`，或在终端：

```bash
./scripts/mirror-control.command --action start
./scripts/mirror-control.command --action status
./scripts/mirror-control.command --action stop
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--no-browser` | 只启动服务，不打开浏览器 |
| `--windowed` | 用普通应用窗口代替 Kiosk 全屏 |
| `--disable-offline-analysis` | 不启动 Offline Worker，训练结束后跳过离线分析 |

启动顺序与服务端口：

| 顺序 | 服务 | 端口 | 健康检查 |
| --- | --- | --- | --- |
| 1 | Offline Worker | 8030 | `/api/v1/health` |
| 2 | Core API | 8011 | `/api/v1/health` |
| 3 | Live Engine | 8020 | `/api/v1/health` |
| 4 | 镜端页面 | 8080 | `http://127.0.0.1:8080` |

已健康运行的服务直接复用；端口被占用但健康检查失败时报错退出，并回收本次已拉起的进程。

## 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `VIGORYSYNC_PYTHON` | 自动探测 | 指定 Python 解释器，优先级最高 |
| `VIGORYSYNC_CAMERA_INDEX` | `0` | 首选摄像头索引（Mac 内置摄像头）；打不开时 Live Engine 仍在 0–4 范围内回退 |
| `VIGORYSYNC_NO_PAUSE` | 未设置 | 设为 `1` 时不等待按键，供脚本间调用 |
| `VIGORYSYNC_AVD` | 未设置 | `start_avd.command` 默认使用的 AVD 名称 |

## 状态与日志

- 会话状态：`webdata/runtime/mirror-state.json`，记录各服务 PID、浏览器 profile 与离线分析开关
- 运行日志：`webdata/runtime/{live-engine,core-api,offline-worker,mirror}.log`
- 错误日志：同名 `.err.log`
- 浏览器 profile：`webdata/runtime/browser-profile`

`--action stop` 会按状态文件逐个核对进程命令行再停止：先发 TERM，3 秒内未退出再 KILL；浏览器按
profile 路径匹配，同样先 TERM 后 KILL，只结束脚本自己拉起的实例。

没有可用的 Python 解释器时 `status` / `stop` 仍可执行：状态文件是本脚本写入的单层 JSON，缺失解释器
时改用 `sed` 降级读取，仍能查看端口占用并停止本次会话。

## 桌面外壳

```bash
./scripts/start_desktop.command
```

后台启动 `apps/desktop/app.py`（pywebview 原生窗口），日志写入 `webdata/runtime/desktop.log` 与
`webdata/runtime/desktop.err.log`，窗口关闭时由应用自行优雅退出。

## Android 模拟器

```bash
./scripts/start_avd.command --list
./scripts/start_avd.command --avd Pixel_7_API_34 --start-services --install-app
```

- 已有同名 AVD 运行时直接复用，否则启动并等待 `sys.boot_completed=1`
- `--start-services` 复用 `mirror-control.command --action start --no-browser`
- `--install-app` 安装 `apps/mobile/build/app/outputs/flutter-apk/app-debug.apk` 后拉起应用
- 模拟器内访问 Core API 用 `http://10.0.2.2:8011`，开发配对码 `482913`

## 与 Windows 版本的差异

- macOS 侧没有安装包与 `VigorSyncLauncher.exe`，桌面壳由 `start_desktop.command` 启动
- 找不到 Chrome/Edge 系列浏览器时退回系统默认浏览器，PowerShell 版本则直接报错
- 摄像头索引默认取 `0`（Mac 内置摄像头），Windows 侧默认取 `1`（USB 彩色摄像头）
