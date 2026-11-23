# VigorSync 目标机环境配置脚本
#
# 用途：在一台全新的 Windows 迷你主机上完成 VigorSync 运行环境的创建与校验。
#       - 检查 Python 3.12 x64
#       - 在 app 目录创建独立 .venv（不复制开发机环境）
#       - 从离线 wheelhouse 安装依赖（或 -Online 走网络）
#       - 验证关键模块可导入、固化 pip freeze
#       - 生成 config\machine.env（含随机密钥），默认不再写入机器级环境变量
#
# 用法（管理员 PowerShell）：
#   .\setup_target_env.ps1 -AppRoot D:\VigorSync\app-0.1.0 -WheelsDir D:\VigorSync\wheels\win_amd64
#   .\setup_target_env.ps1 -Online
#   .\setup_target_env.ps1 -Recreate            # 删除并重建 .venv
#
# 说明：machine.env 由 apps\desktop\env_file.py（桌面壳）和 scripts\machine-env.ps1
#       （源码模式启动脚本）自动加载，进程环境变量优先；
#       只有需要兼容旧流程时才加 -MachineEnv 写入机器级环境变量。

[CmdletBinding()]
param(
    [string]$AppRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$WheelsDir = "D:\VigorSync\wheels\win_amd64",
    [string]$ConfigDir = (Join-Path $AppRoot "config"),
    [string]$PythonExe,
    [switch]$Online,
    [switch]$Recreate,
    [switch]$MachineEnv,
    [switch]$NoMachineEnv,
    [switch]$SkipDeps,
    [switch]$SkipVerify
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$script:StepIndex = 0
$script:StepTotal = 6

function Write-Step {
    param([string]$Message)
    $script:StepIndex++
    Write-Host ""
    Write-Host ("[{0}/{1}] {2}" -f $script:StepIndex, $script:StepTotal, $Message) -ForegroundColor Cyan
}

function Write-Ok {
    param([string]$Message)
    Write-Host ("  OK  {0}" -f $Message) -ForegroundColor Green
}

function Write-Warn {
    param([string]$Message)
    Write-Host ("  !!  {0}" -f $Message) -ForegroundColor Yellow
}

function Write-Fail {
    param([string]$Message)
    Write-Host ("  XX  {0}" -f $Message) -ForegroundColor Red
}

function Test-IsAdmin {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Content)
    $encoding = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $encoding)
}

# 返回候选解释器的 版本|位数，失败返回 $null
function Get-PythonInfo {
    param([string]$Exe, [string[]]$Prefix)

    $argList = @()
    $argList += $Prefix
    $argList += @(
        "-c",
        "import sys,struct;print(str(sys.version_info[0])+'.'+str(sys.version_info[1])+'|'+str(struct.calcsize('P')*8))"
    )

    try {
        $output = & $Exe @argList 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
    }
    catch {
        return $null
    }

    $text = $output | Where-Object { $_ } | Select-Object -First 1
    if (-not $text) { return $null }
    $parts = $text.ToString().Trim().Split("|")
    if ($parts.Count -ne 2) { return $null }

    return [pscustomobject]@{
        Version = $parts[0]
        Bits    = [int]$parts[1]
    }
}

function Resolve-TargetPython {
    param([string]$Explicit)

    $candidates = New-Object System.Collections.Generic.List[object]

    if ($Explicit) {
        $candidates.Add([pscustomobject]@{ Exe = $Explicit; Prefix = @(); Label = $Explicit })
    }

    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if (-not $pyLauncher) { $pyLauncher = Get-Command py -ErrorAction SilentlyContinue }
    if ($pyLauncher) {
        $candidates.Add([pscustomobject]@{
            Exe    = $pyLauncher.Source
            Prefix = @("-3.12")
            Label  = "py -3.12"
        })
    }

    $pythonCmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $pythonCmd) { $pythonCmd = Get-Command python -ErrorAction SilentlyContinue }
    if ($pythonCmd) {
        $candidates.Add([pscustomobject]@{
            Exe    = $pythonCmd.Source
            Prefix = @()
            Label  = $pythonCmd.Source
        })
    }

    $found = New-Object System.Collections.Generic.List[object]
    foreach ($candidate in $candidates) {
        $info = Get-PythonInfo -Exe $candidate.Exe -Prefix $candidate.Prefix
        if ($null -eq $info) { continue }
        Write-Host ("  发现解释器 {0} -> {1} 位 {2}" -f $candidate.Label, $info.Bits, $info.Version)
        if ($info.Version -eq "3.12" -and $info.Bits -eq 64) {
            $found.Add($candidate)
        }
    }

    if ($found.Count -eq 0) {
        throw "未找到 CPython 3.12 x64。请先安装 Python 3.12（64 位），或通过 -PythonExe 指定解释器路径。注意不要使用 Anaconda 环境。"
    }

    return $found[0]
}

function Assert-AppRoot {
    param([string]$Root)

    $required = @(
        "apps\desktop\app.py",
        "apps\mirror\web\index.html",
        "services\core-api\requirements.txt",
        "services\live-engine\requirements.txt",
        "services\offline-worker\requirements.txt",
        "apps\desktop\requirements.txt"
    )

    foreach ($item in $required) {
        $path = Join-Path $Root $item
        if (-not (Test-Path -LiteralPath $path)) {
            throw "app 目录不完整，缺少 $item（AppRoot=$Root）"
        }
    }
    Write-Ok "app 目录结构完整：$Root"

    if (-not (Test-Path -LiteralPath (Join-Path $Root "VigorSyncLauncher.exe"))) {
        Write-Warn "未找到 VigorSyncLauncher.exe，桌面壳无法通过启动器启动（可先用 scripts\start_desktop.cmd 验证）"
    }
}

function Assert-Wheelhouse {
    param([string]$Dir)

    if (-not (Test-Path -LiteralPath $Dir)) {
        throw "wheelhouse 不存在：$Dir。离线安装需要预先生成的 wheels\win_amd64 目录。"
    }

    $checks = @("jaxlib*", "mediapipe*", "opencv_contrib_python*", "numpy*")
    foreach ($pattern in $checks) {
        $hit = Get-ChildItem -LiteralPath $Dir -Filter $pattern -File -ErrorAction SilentlyContinue
        if (-not $hit) {
            throw "wheelhouse 中缺少 $pattern，离线安装会失败。请回到开发机重新生成 wheelhouse。"
        }
    }

    $sourcePackages = Get-ChildItem -LiteralPath $Dir -File |
        Where-Object { $_.Extension -in @(".gz", ".zip") -and $_.Name -like "*tar.gz" }
    if ($sourcePackages) {
        Write-Warn ("wheelhouse 中混有源码包：{0}" -f (($sourcePackages | Select-Object -First 3 -ExpandProperty Name) -join ", "))
    }

    $count = (Get-ChildItem -LiteralPath $Dir -Filter *.whl -File).Count
    Write-Ok "wheelhouse 可用，共 $count 个 whl"
}

function New-Venv {
    param([string]$Root, [string]$Exe, [string[]]$Prefix, [bool]$Rebuild)

    $venvDir = Join-Path $Root ".venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"

    if ($Rebuild -and (Test-Path -LiteralPath $venvDir)) {
        Write-Host "  删除已有 .venv ..."
        Remove-Item -LiteralPath $venvDir -Recurse -Force
    }

    if (Test-Path -LiteralPath $venvPython) {
        Write-Ok "复用已有 .venv：$venvDir"
        return $venvPython
    }

    Write-Host "  创建 .venv：$venvDir"
    $argList = @()
    $argList += $Prefix
    $argList += @("-m", "venv", $venvDir)
    & $Exe @argList
    if ($LASTEXITCODE -ne 0) {
        throw "创建 .venv 失败，退出码 $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $venvPython)) {
        throw "创建 .venv 后未找到 $venvPython"
    }
    Write-Ok "虚拟环境已创建"
    return $venvPython
}

function Install-Dependencies {
    param([string]$VenvPython, [string]$Root, [string]$Wheels, [bool]$UseOnline)

    $requirements = @(
        "services\core-api\requirements.txt",
        "services\live-engine\requirements.txt",
        "services\offline-worker\requirements.txt",
        "apps\desktop\requirements.txt"
    )

    if ($UseOnline) {
        Write-Host "  在线升级 pip ..."
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { throw "升级 pip 失败" }
    }

    $argList = @("-m", "pip", "install")
    if (-not $UseOnline) {
        $argList += @("--no-index", "--find-links", $Wheels)
        $argList += "--disable-pip-version-check"
    }
    foreach ($req in $requirements) {
        $argList += @("-r", (Join-Path $Root $req))
    }

    $modeText = if ($UseOnline) { "在线" } else { "离线 wheelhouse" }
    Write-Host ("  安装依赖（{0}）..." -f $modeText)
    & $VenvPython @argList
    if ($LASTEXITCODE -ne 0) {
        throw "依赖安装失败，退出码 $LASTEXITCODE。离线安装失败时优先检查 wheelhouse 是否与 Python 3.12 x64 匹配。"
    }
    Write-Ok "依赖安装完成"
}

function Test-RuntimeImports {
    param([string]$VenvPython, [string]$Root)

    $oldPythonPath = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = @(
            (Join-Path $Root "services\core-api\src"),
            (Join-Path $Root "services\live-engine\src"),
            (Join-Path $Root "services\offline-worker\src")
        ) -join ";"

        $check = @(
            "import cv2, mediapipe, numpy, uvicorn",
            "print('cv2', cv2.__version__)",
            "print('mediapipe', mediapipe.__version__)",
            "import vigorsync_core, vigorsync_live, vigorsync_offline",
            "print('vigorsync modules ok')"
        ) -join "; "

        & $VenvPython -c $check
        if ($LASTEXITCODE -ne 0) {
            throw "运行时模块导入失败，请检查依赖与 PYTHONPATH"
        }
        Write-Ok "关键模块可导入"

        & $VenvPython -c "import webview; print('pywebview', getattr(webview, '__version__', 'unknown'))"
        if ($LASTEXITCODE -ne 0) {
            throw "pywebview 导入失败，桌面窗口无法启动"
        }
        Write-Ok "pywebview 可导入"
    }
    finally {
        $env:PYTHONPATH = $oldPythonPath
    }
}

function Save-PipFreeze {
    param([string]$VenvPython, [string]$TargetDir, [string]$VersionTag)

    if (-not (Test-Path -LiteralPath $TargetDir)) {
        New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
    }
    $path = Join-Path $TargetDir ("pip-freeze-{0}.txt" -f $VersionTag)
    & $VenvPython -m pip freeze | Set-Content -LiteralPath $path -Encoding UTF8
    Write-Ok "依赖清单已固化：$path"
}

function Initialize-MachineEnv {
    param([string]$TargetDir)

    if (-not (Test-Path -LiteralPath $TargetDir)) {
        New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
    }

    $path = Join-Path $TargetDir "machine.env"

    $liveToken = [guid]::NewGuid().ToString("N")
    $pairingCode = -join ((48..57) | Get-Random -Count 6 | ForEach-Object { [char]$_ })

    $defaults = [ordered]@{
        "VIGORSYNC_CORE_HOST"                 = "0.0.0.0"
        "VIGORSYNC_CORE_PORT"                 = "8011"
        "VIGORSYNC_LIVE_HOST"                 = "127.0.0.1"
        "VIGORSYNC_LIVE_PORT"                 = "8020"

        "VIGORSYNC_CAMERA_INDEX"              = "1"
        "VIGORSYNC_CAMERA_BACKEND"            = "dshow"
        "VIGORSYNC_CAMERA_WIDTH"              = "640"
        "VIGORSYNC_CAMERA_HEIGHT"             = "480"
        "VIGORSYNC_CAMERA_FPS"                = "30"
        "VIGORSYNC_INFERENCE_FPS"             = "20"
        "VIGORSYNC_PREVIEW_FPS"               = "15"

        "VIGORSYNC_TTS_ENABLED"               = "1"
        "VIGORSYNC_TTS_VOICE"                 = "Huihui"
        "VIGORSYNC_TTS_RATE"                  = "170"
        "VIGORSYNC_TTS_VOLUME"                = "1.0"

        "VIGORSYNC_WEATHER_LOCATION"          = "深圳"
        "VIGORSYNC_WEATHER_LATITUDE"          = "22.5431"
        "VIGORSYNC_WEATHER_LONGITUDE"         = "114.0579"

        "VIGORYSYNC_DISCOVERY_ENABLED"        = "1"
        "VIGORYSYNC_DISCOVERY_PORT"           = "8765"
        "VIGORYSYNC_MIRROR_NAME"              = "VigorSync Mirror"

        "VIGORSYNC_PAIRING_CODE"              = $pairingCode
        "VIGORSYNC_MIRROR_TOKEN"              = ([guid]::NewGuid().ToString("N"))
        "VIGORYSYNC_OFFLINE_INTERNAL_TOKEN"   = ([guid]::NewGuid().ToString("N"))
        "VIGORYSYNC_LIVE_INTERNAL_TOKEN"      = $liveToken
        "VIGORSYNC_INTERNAL_TOKEN"            = $liveToken
    }

    if (-not (Test-Path -LiteralPath $path)) {
        $lines = New-Object System.Collections.Generic.List[string]
        $lines.Add("# VigorSync 本机配置（不提交 Git，不写入日志）")
        $lines.Add("# 摄像头索引必须现场探测后填写，默认值仅供首次启动")
        $lines.Add("")
        foreach ($key in $defaults.Keys) {
            $lines.Add(("{0}={1}" -f $key, $defaults[$key]))
        }
        $lines.Add("")
        $lines.Add("# 可选：关闭 Live 调试接口前先确认镜端页面只依赖 Core 的 /dev/v1")
        $lines.Add("# VIGORSYNC_ENABLE_DEV_API=0")
        Write-Utf8NoBom -Path $path -Content ($lines -join "`r`n")
        Write-Ok "已生成配置模板：$path"
    }
    else {
        # 只补齐缺失键，不覆盖现场已修改的值
        $existing = @{}
        Get-Content -LiteralPath $path | ForEach-Object {
            $line = $_.Trim()
            if (-not $line -or $line.StartsWith("#")) { return }
            $index = $line.IndexOf("=")
            if ($index -le 0) { return }
            $null = $existing[$line.Substring(0, $index).Trim()] = $true
        }

        $missing = New-Object System.Collections.Generic.List[string]
        foreach ($key in $defaults.Keys) {
            if (-not $existing.ContainsKey($key)) {
                $missing.Add(("{0}={1}" -f $key, $defaults[$key]))
            }
        }

        if ($missing.Count -gt 0) {
            Add-Content -LiteralPath $path -Value ("`r`n# 以下为自动补齐项（{0}）" -f (Get-Date -Format "yyyy-MM-dd HH:mm"))
            $missing | Add-Content -LiteralPath $path
            Write-Ok ("已补齐 {0} 个缺失配置项：{1}" -f $missing.Count, $path)
        }
        else {
            Write-Ok "配置文件已存在且完整：$path"
        }
    }

    return $path
}

function Read-MachineEnv {
    param([string]$Path)

    $settings = [ordered]@{}
    Get-Content -LiteralPath $Path | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#")) { return }
        $index = $line.IndexOf("=")
        if ($index -le 0) { return }
        $key = $line.Substring(0, $index).Trim()
        $value = $line.Substring($index + 1).Trim()
        if ($key) { $null = $settings[$key] = $value }
    }
    return $settings
}

function Set-MachineVariables {
    param([System.Collections.Specialized.OrderedDictionary]$Settings)

    foreach ($key in $Settings.Keys) {
        [Environment]::SetEnvironmentVariable($key, [string]$Settings[$key], "Machine")
    }
    Write-Ok ("已写入 {0} 个机器级环境变量" -f $Settings.Count)
}

# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"

if (-not (Test-Path -LiteralPath $ConfigDir)) {
    New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
}

$transcriptPath = Join-Path $ConfigDir ("setup-{0}.log" -f $stamp)
try {
    Start-Transcript -LiteralPath $transcriptPath -Force | Out-Null
}
catch {
    Write-Warn "无法开启日志记录：$($_.Exception.Message)"
}

$exitCode = 0
try {
    Write-Host "VigorSync 目标机环境配置" -ForegroundColor White
    Write-Host ("  AppRoot   : {0}" -f $AppRoot)
    Write-Host ("  WheelsDir : {0}" -f $WheelsDir)
    Write-Host ("  ConfigDir : {0}" -f $ConfigDir)

    Write-Step "校验 app 目录结构"
    Assert-AppRoot -Root $AppRoot

    Write-Step "定位 CPython 3.12 x64"
    $python = Resolve-TargetPython -Explicit $PythonExe
    Write-Ok ("使用解释器：{0}（{1} 位）" -f $python.Label, 64)

    Write-Step "创建独立虚拟环境"
    $venvPython = New-Venv -Root $AppRoot -Exe $python.Exe -Prefix $python.Prefix -Rebuild ([bool]$Recreate)

    Write-Step "安装运行依赖"
    if ($SkipDeps) {
        Write-Warn "已跳过依赖安装（-SkipDeps）"
    }
    elseif ($Online) {
        Install-Dependencies -VenvPython $venvPython -Root $AppRoot -Wheels $WheelsDir -UseOnline $true
    }
    else {
        Assert-Wheelhouse -Dir $WheelsDir
        Install-Dependencies -VenvPython $venvPython -Root $AppRoot -Wheels $WheelsDir -UseOnline $false
    }

    Write-Step "验证运行时并固化依赖清单"
    if ($SkipVerify) {
        Write-Warn "已跳过导入验证（-SkipVerify）"
    }
    else {
        Test-RuntimeImports -VenvPython $venvPython -Root $AppRoot
    }

    $versionFile = Join-Path $AppRoot "VERSION"
    $versionTag = if (Test-Path -LiteralPath $versionFile) {
        (Get-Content -LiteralPath $versionFile -TotalCount 1).Trim()
    }
    else {
        "unversioned-$stamp"
    }
    Save-PipFreeze -VenvPython $venvPython -TargetDir $ConfigDir -VersionTag $versionTag

    Write-Step "生成本机配置"
    $envPath = Initialize-MachineEnv -TargetDir $ConfigDir
    $settings = Read-MachineEnv -Path $envPath

    if ($MachineEnv -and -not $NoMachineEnv) {
        if (Test-IsAdmin) {
            Set-MachineVariables -Settings $settings
            Write-Warn "机器级环境变量对已运行的程序不生效，配置完成后需要重新登录或重启桌面壳。"
        }
        else {
            Write-Warn "当前不是管理员权限，跳过写入机器级环境变量。"
        }
    }
    elseif ($NoMachineEnv) {
        Write-Ok "已按 -NoMachineEnv 跳过写入机器级环境变量。"
    }
    else {
        Write-Ok "machine.env 已生成，桌面壳与启动脚本会自动加载，无需写入系统环境变量。"
    }

    Write-Host ""
    Write-Host "配置完成。" -ForegroundColor Green
    Write-Host ""
    Write-Host "下一步：" -ForegroundColor White
    Write-Host "  1. 摄像头逐索引探测（务必先做，索引可能不是 1）："
    Write-Host ("     `$env:PYTHONPATH = '{0}\services\live-engine\src'" -f $AppRoot)
    Write-Host ("     {0} {1}\services\live-engine\scripts\smoke_camera.py --camera-index 0 --frames 20" -f $venvPython, $AppRoot)
    Write-Host "  2. 记录驱动实际分辨率与帧率，必要时修改 machine.env 中的摄像头参数："
    Write-Host ("     $envPath")
    Write-Host "  3. 无摄像头启动检查："
    Write-Host ("     {0} {1}\apps\desktop\app.py --headless --seconds 20" -f $venvPython, $AppRoot)
    Write-Host "  4. 启动桌面壳："
    Write-Host ("     {0}\VigorSyncLauncher.exe" -f $AppRoot)
    Write-Host "  5. 查看或修改密钥（配对码、内部令牌）："
    Write-Host ("     $envPath")
    Write-Host ("  配置日志：{0}" -f $transcriptPath)
}
catch {
    Write-Fail $_.Exception.Message
    Write-Host ""
    Write-Host "配置未完成，请按上面的错误信息处理后重试。" -ForegroundColor Red
    $exitCode = 1
}
finally {
    try { Stop-Transcript | Out-Null } catch { }
}

exit $exitCode
