#Requires -Version 5.1
<#
.SYNOPSIS
    VigorSync 部署健康巡检（一键）。

.DESCRIPTION
    面向部署现场的一次性自检脚本，覆盖环境与安装、摄像头、Pose 模型、
    Live Engine、Core、Offline Worker、存储、手机连接、音频和镜端页面。
    只做只读探测和 1-4 MB 临时写入测试，不修改业务数据。
    应用未启动时，运行态检查标记为 SKIP；只要检测到任一服务在运行，
    缺失的服务会判定为 FAIL，便于区分“未部署”和“部署后掉线”。

.PARAMETER Root
    应用目录，默认自动查找源码目录或 Program Files\VigorSync Mirror。

.PARAMETER WebData
    数据目录（webdata），默认安装版为 %LOCALAPPDATA%\VigorSync\webdata。

.PARAMETER TimeoutSec
    HTTP 探测超时秒数，默认 5；失败会自动重试一次。

.PARAMETER Json
    只输出 JSON，便于部署流水线解析。

.PARAMETER Strict
    存在 WARN 时也返回非零退出码。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\check_deploy.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\check_deploy.ps1 -Json -Strict

.NOTES
    退出码：0 通过（允许存在 WARN）；1 存在 FAIL（-Strict 时 WARN 也算失败）；2 无法定位应用或数据目录。
    脚本只做只读探测和临时文件写入测试，不修改训练数据、数据库和配置。
#>
[CmdletBinding()]
param(
    [string]$Root,
    [string]$WebData,
    [int]$TimeoutSec = 5,
    [switch]$Json,
    [switch]$Strict
)

$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$script:Results = New-Object System.Collections.ArrayList
$script:MachineEnv = @{}

function Add-Result {
    param(
        [string]$Id,
        [string]$Group,
        [string]$Name,
        [string]$Status,
        [string]$Message,
        [string]$Hint = '',
        [hashtable]$Data = @{}
    )
    [void]$script:Results.Add([pscustomobject]@{
            id      = $Id
            group   = $Group
            name    = $Name
            status  = $Status
            message = $Message
            hint    = $Hint
            data    = $Data
        })
}

function Resolve-AppRoot {
    param([string]$Requested)
    if ($Requested) {
        if (Test-Path -LiteralPath $Requested) {
            return (Resolve-Path -LiteralPath $Requested).Path
        }
        return $null
    }

    $candidates = New-Object System.Collections.ArrayList
    if ($PSScriptRoot) {
        [void]$candidates.Add((Split-Path -Parent $PSScriptRoot))
    }
    if ($env:ProgramFiles) {
        [void]$candidates.Add((Join-Path $env:ProgramFiles 'VigorSync Mirror'))
    }
    $pf86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if ($pf86) {
        [void]$candidates.Add((Join-Path $pf86 'VigorSync Mirror'))
    }
    if ($env:LOCALAPPDATA) {
        [void]$candidates.Add((Join-Path $env:LOCALAPPDATA 'Programs\VigorSync Mirror'))
    }

    foreach ($candidate in $candidates) {
        if ((Test-Path -LiteralPath (Join-Path $candidate 'VigorSyncDesktop.exe')) -or
            (Test-Path -LiteralPath (Join-Path $candidate 'apps\desktop\app.py'))) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    return $null
}

function Read-EnvFile {
    param([string]$Path)
    $values = @{}
    if (-not (Test-Path -LiteralPath $Path)) {
        return $values
    }
    foreach ($raw in (Get-Content -LiteralPath $Path -Encoding UTF8 -ErrorAction SilentlyContinue)) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        if ($line.StartsWith('export ')) { $line = $line.Substring(7).Trim() }
        $index = $line.IndexOf('=')
        if ($index -lt 1) { continue }
        $key = $line.Substring(0, $index).Trim()
        if ($key -notmatch '^[A-Za-z_][A-Za-z0-9_]*$') { continue }
        $value = $line.Substring($index + 1).Trim()
        if ($value.Length -ge 2 -and
            (($value.StartsWith('"') -and $value.EndsWith('"')) -or
             ($value.StartsWith("'") -and $value.EndsWith("'")))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        $values[$key] = $value
    }
    return $values
}

function Get-Setting {
    param([string]$Name, [string]$Default = '')
    $existing = [Environment]::GetEnvironmentVariable($Name)
    if ($null -ne $existing -and $existing -ne '') {
        return $existing
    }
    if ($script:MachineEnv.ContainsKey($Name)) {
        return [string]$script:MachineEnv[$Name]
    }
    return $Default
}

function Test-TcpPort {
    param(
        [int]$Port,
        [string]$ComputerName = '127.0.0.1',
        [int]$Milliseconds = 700
    )
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect($ComputerName, $Port, $null, $null)
        if (-not $async.AsyncWaitHandle.WaitOne($Milliseconds)) {
            return $false
        }
        $client.EndConnect($async)
        return $true
    }
    catch {
        return $false
    }
    finally {
        $client.Close()
    }
}

function Get-PortOwner {
    param([int]$Port)
    try {
        $connection = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction Stop |
            Select-Object -First 1
        if ($connection) {
            $process = Get-Process -Id $connection.OwningProcess -ErrorAction SilentlyContinue
            if ($process) {
                return ('{0} (PID {1})' -f $process.ProcessName, $connection.OwningProcess)
            }
        }
    }
    catch { }
    return '未知进程'
}

function Invoke-Health {
    param([string]$Url)
    $lastError = $null
    for ($attempt = 1; $attempt -le 2; $attempt++) {
        try {
            $response = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec $TimeoutSec -ErrorAction Stop
            $body = $null
            if ($response.Content) {
                try { $body = $response.Content | ConvertFrom-Json } catch { }
            }
            return [pscustomobject]@{
                ok     = ($response.StatusCode -ge 200 -and $response.StatusCode -lt 400)
                status = $response.StatusCode
                body   = $body
                error  = $null
            }
        }
        catch {
            $lastError = $_
            if ($attempt -lt 2) {
                Start-Sleep -Milliseconds 300
            }
        }
    }
    return [pscustomobject]@{
        ok     = $false
        status = $null
        body   = $null
        error  = $lastError.Exception.Message
    }
}

function Get-DiskInfo {
    param([string]$Path)
    try {
        $full = [System.IO.Path]::GetFullPath($Path)
        $rootPath = [System.IO.Path]::GetPathRoot($full)
        $drive = New-Object System.IO.DriveInfo($rootPath)
        return [pscustomobject]@{
            free  = $drive.AvailableFreeSpace
            total = $drive.TotalSize
        }
    }
    catch {
        return $null
    }
}

function Test-Writable {
    param(
        [string]$Directory,
        [int]$Bytes = 1048576
    )
    $probe = Join-Path $Directory ('.vigorsync-check-{0}.tmp' -f ([guid]::NewGuid().ToString('N')))
    try {
        $buffer = New-Object byte[] $Bytes
        [System.IO.File]::WriteAllBytes($probe, $buffer)
        Remove-Item -LiteralPath $probe -Force -ErrorAction Stop
        return $true
    }
    catch {
        if (Test-Path -LiteralPath $probe) {
            Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        }
        return $false
    }
}

function Test-SqliteHeader {
    param([string]$Path)
    try {
        $stream = [System.IO.File]::Open($Path, 'Open', 'Read', 'ReadWrite')
        try {
            $buffer = New-Object byte[] 16
            $read = $stream.Read($buffer, 0, 16)
            if ($read -le 0) { return $false }
            $text = [System.Text.Encoding]::ASCII.GetString($buffer, 0, $read)
            return $text.StartsWith('SQLite format 3')
        }
        finally {
            $stream.Close()
        }
    }
    catch {
        return $false
    }
}

function Get-CheckGroups {
    return @(
        '环境与安装'
        '摄像头'
        'Pose 推理'
        'Live Engine'
        'Core'
        'Offline Worker'
        '存储'
        '手机连接'
        '音频'
        '镜端页面'
        '运行日志'
    )
}

# ---------------------------------------------------------------- 定位与初始化

$appRoot = Resolve-AppRoot -Requested $Root
if (-not $appRoot) {
    Write-Host '未找到 VigorSync 应用目录。请使用 -Root 指定安装目录或源码目录。' -ForegroundColor Red
    exit 2
}

$isInstalled = Test-Path -LiteralPath (Join-Path $appRoot 'VigorSyncDesktop.exe')

if ($WebData) {
    if (-not (Test-Path -LiteralPath $WebData)) {
        Write-Host ('数据目录不存在：{0}' -f $WebData) -ForegroundColor Red
        exit 2
    }
    $webdata = (Resolve-Path -LiteralPath $WebData).Path
}
elseif (Get-Setting 'VIGORSYNC_WEBDATA_ROOT') {
    $webdata = Get-Setting 'VIGORSYNC_WEBDATA_ROOT'
}
elseif ($isInstalled) {
    $webdata = Join-Path (Join-Path $env:LOCALAPPDATA 'VigorSync') 'webdata'
}
else {
    $webdata = Join-Path $appRoot 'webdata'
}

$envCandidates = New-Object System.Collections.ArrayList
if ($env:VIGORSYNC_ENV_FILE) {
    [void]$envCandidates.Add($env:VIGORSYNC_ENV_FILE)
}
[void]$envCandidates.Add((Join-Path $appRoot 'config\machine.env'))
$dataBase = Split-Path -Parent $webdata
if ($dataBase) {
    [void]$envCandidates.Add((Join-Path $dataBase 'config\machine.env'))
}
$envFile = $null
foreach ($candidate in $envCandidates) {
    if (Test-Path -LiteralPath $candidate) {
        $script:MachineEnv = Read-EnvFile -Path $candidate
        $envFile = (Resolve-Path -LiteralPath $candidate).Path
        break
    }
}

$livePort = [int](Get-Setting 'VIGORSYNC_LIVE_PORT' '8020')
$corePort = [int](Get-Setting 'VIGORSYNC_CORE_PORT' '8011')
$offlinePort = [int](Get-Setting 'VIGORSYNC_OFFLINE_PORT' '8030')
$mirrorPort = 8080
$discoveryPort = [int](Get-Setting 'VIGORSYNC_DISCOVERY_PORT' '8765')

$serviceUp = @{
    live    = Test-TcpPort -Port $livePort
    core    = Test-TcpPort -Port $corePort
    offline = Test-TcpPort -Port $offlinePort
    mirror  = Test-TcpPort -Port $mirrorPort
}
$anyServiceUp = $false
foreach ($value in $serviceUp.Values) {
    if ($value) { $anyServiceUp = $true }
}

# ---------------------------------------------------------------- 环境与安装

try {
    $os = [Environment]::OSVersion.Version
    $is64 = [Environment]::Is64BitOperatingSystem
    $message = ('Windows {0}.{1}.{2}' -f $os.Major, $os.Minor, $os.Build)
    if ($os.Major -lt 10) {
        Add-Result -Id 'env.os' -Group '环境与安装' -Name '操作系统' -Status 'FAIL' `
            -Message ($message + '，低于 Windows 10') -Hint '安装程序要求 Windows 10 x64 及以上'
    }
    elseif (-not $is64) {
        Add-Result -Id 'env.os' -Group '环境与安装' -Name '操作系统' -Status 'FAIL' `
            -Message ($message + '，系统不是 64 位') -Hint 'VigorSync 仅提供 x64 版本'
    }
    else {
        Add-Result -Id 'env.os' -Group '环境与安装' -Name '操作系统' -Status 'PASS' -Message $message
    }
}
catch {
    Add-Result -Id 'env.os' -Group '环境与安装' -Name '操作系统' -Status 'WARN' `
        -Message '无法读取系统版本信息'
}

if ($isInstalled) {
    $hasRuntime = Test-Path -LiteralPath (Join-Path $appRoot '_internal')
    if ($hasRuntime) {
        Add-Result -Id 'env.install' -Group '环境与安装' -Name '安装文件' -Status 'PASS' `
            -Message ('安装目录完整：{0}' -f $appRoot)
    }
    else {
        Add-Result -Id 'env.install' -Group '环境与安装' -Name '安装文件' -Status 'WARN' `
            -Message ('缺少 _internal 运行时目录：{0}' -f $appRoot) `
            -Hint '安装可能不完整，建议使用安装包重新安装'
    }
}
else {
    $requiredPaths = @(
        'apps\desktop\app.py'
        'apps\mirror\web\index.html'
        'services\live-engine\src'
        'services\core-api\src'
        'services\offline-worker\src'
    )
    $missing = @()
    foreach ($relative in $requiredPaths) {
        if (-not (Test-Path -LiteralPath (Join-Path $appRoot $relative))) {
            $missing += $relative
        }
    }
    if ($missing.Count -gt 0) {
        Add-Result -Id 'env.install' -Group '环境与安装' -Name '源码文件' -Status 'FAIL' `
            -Message ('缺少必要目录：{0}' -f ($missing -join '、')) `
            -Hint '确认 -Root 指向 VigorSync 工作区根目录'
    }
    else {
        Add-Result -Id 'env.install' -Group '环境与安装' -Name '源码文件' -Status 'PASS' `
            -Message ('源码目录完整：{0}' -f $appRoot)
    }
}

try {
    if (-not (Test-Path -LiteralPath $webdata)) {
        New-Item -ItemType Directory -Path $webdata -Force | Out-Null
    }
    if (Test-Writable -Directory $webdata) {
        Add-Result -Id 'env.data' -Group '环境与安装' -Name '数据目录' -Status 'PASS' `
            -Message ('可写：{0}' -f $webdata)
    }
    else {
        Add-Result -Id 'env.data' -Group '环境与安装' -Name '数据目录' -Status 'FAIL' `
            -Message ('不可写：{0}' -f $webdata) -Hint '检查目录权限或改用 -WebData 指定其他位置'
    }
}
catch {
    Add-Result -Id 'env.data' -Group '环境与安装' -Name '数据目录' -Status 'FAIL' `
        -Message ('无法创建或写入：{0}' -f $webdata)
}

if ($envFile) {
    Add-Result -Id 'env.config' -Group '环境与安装' -Name '配置文件' -Status 'PASS' `
        -Message ('已加载 {0}（{1} 项）' -f $envFile, $script:MachineEnv.Count)
}
else {
    Add-Result -Id 'env.config' -Group '环境与安装' -Name '配置文件' -Status 'WARN' `
        -Message '未找到 config\machine.env，使用默认配置' `
        -Hint '生产部署建议显式配置端口、配对码和 TTS 语音'
}

# ---------------------------------------------------------------- 摄像头

$cameras = @()
try {
    if (Get-Command Get-PnpDevice -ErrorAction SilentlyContinue) {
        $cameras = @(Get-PnpDevice -ErrorAction Stop |
            Where-Object { $_.Status -eq 'OK' -and $_.Class -in @('Camera', 'Image') })
    }
    else {
        $cameras = @(Get-CimInstance Win32_PnPEntity -ErrorAction Stop |
            Where-Object { $_.PNPClass -in @('Camera', 'Image') })
    }
}
catch { }

if ($cameras.Count -eq 0) {
    Add-Result -Id 'camera.device' -Group '摄像头' -Name '设备检测' -Status 'FAIL' `
        -Message '未检测到可用摄像头设备' `
        -Hint '检查 USB 连接，以及 设置 > 隐私和安全性 > 相机 是否允许桌面应用访问'
}
else {
    $cameraNames = @($cameras | ForEach-Object {
            $name = $_.FriendlyName
            if (-not $name) { $name = $_.Name }
            if ($name) { $name }
        })
    Add-Result -Id 'camera.device' -Group '摄像头' -Name '设备检测' -Status 'PASS' `
        -Message ('检测到 {0} 个摄像头：{1}' -f $cameras.Count, ($cameraNames -join '、'))
}

# ---------------------------------------------------------------- Pose 推理

$poseModels = @(
    (Join-Path $appRoot '_internal\mediapipe\modules\pose_landmark\pose_landmark_lite.tflite')
    (Join-Path $appRoot '_internal\mediapipe\modules\pose_landmark\pose_landmark_full.tflite')
    (Join-Path $appRoot 'dist\VigorSyncDesktop\_internal\mediapipe\modules\pose_landmark\pose_landmark_lite.tflite')
    (Join-Path $appRoot '.venv\Lib\site-packages\mediapipe\modules\pose_landmark\pose_landmark_lite.tflite')
    (Join-Path $appRoot '.venv\Lib\site-packages\mediapipe\modules\pose_landmark\pose_landmark_full.tflite')
)
$poseModel = $poseModels |
    Where-Object { Test-Path -LiteralPath $_ } |
    Select-Object -First 1

if ($poseModel) {
    Add-Result -Id 'pose.model' -Group 'Pose 推理' -Name '模型文件' -Status 'PASS' `
        -Message ('已就绪：{0}' -f (Split-Path -Leaf $poseModel)) `
        -Hint '推理延迟和置信度需要在训练会话中观察'
}
else {
    Add-Result -Id 'pose.model' -Group 'Pose 推理' -Name '模型文件' -Status 'FAIL' `
        -Message '未找到 MediaPipe Pose 模型文件' `
        -Hint '检查 _internal\mediapipe\modules\pose_landmark 是否存在'
}

# ---------------------------------------------------------------- 服务探测

if (-not $serviceUp.live) {
    if ($anyServiceUp) {
        Add-Result -Id 'live.health' -Group 'Live Engine' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 未监听' -f $livePort) `
            -Hint ('端口被 {0} 占用，或 Live Engine 启动失败；查看 webdata\runtime\live-engine.err.log' -f (Get-PortOwner -Port $livePort))
    }
    else {
        Add-Result -Id 'live.health' -Group 'Live Engine' -Name '服务状态' -Status 'SKIP' `
            -Message ('端口 {0} 未监听（应用未启动）' -f $livePort)
    }
}
else {
    $probe = Invoke-Health -Url ('http://127.0.0.1:{0}/api/v1/health' -f $livePort)
    if ($probe.ok) {
        $version = '-'
        if ($probe.body -and $probe.body.version) { $version = $probe.body.version }
        $active = 0
        if ($probe.body -and $probe.body.active_sessions) {
            $active = @($probe.body.active_sessions).Count
        }
        Add-Result -Id 'live.health' -Group 'Live Engine' -Name '服务状态' -Status 'PASS' `
            -Message ('健康检查正常，版本 {0}，活跃会话 {1}' -f $version, $active)
    }
    else {
        Add-Result -Id 'live.health' -Group 'Live Engine' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 已监听，但 /api/v1/health 探测失败' -f $livePort) `
            -Hint '查看 webdata\runtime\live-engine.err.log'
    }
}

if (-not $serviceUp.core) {
    if ($anyServiceUp) {
        Add-Result -Id 'core.health' -Group 'Core' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 未监听' -f $corePort) `
            -Hint ('查看 webdata\runtime\core-api.err.log；端口占用：{0}' -f (Get-PortOwner -Port $corePort))
    }
    else {
        Add-Result -Id 'core.health' -Group 'Core' -Name '服务状态' -Status 'SKIP' `
            -Message ('端口 {0} 未监听（应用未启动）' -f $corePort)
    }
}
else {
    $probe = Invoke-Health -Url ('http://127.0.0.1:{0}/api/v1/health' -f $corePort)
    if ($probe.ok) {
        $liveStatus = '-'
        $offlineStatus = '-'
        if ($probe.body) {
            if ($probe.body.live_engine) { $liveStatus = $probe.body.live_engine }
            if ($probe.body.offline_worker) { $offlineStatus = $probe.body.offline_worker }
        }
        if ($liveStatus -eq 'ok' -and $offlineStatus -ne 'unavailable') {
            Add-Result -Id 'core.health' -Group 'Core' -Name '服务状态' -Status 'PASS' `
                -Message ('健康检查正常（live={0}, offline={1}）' -f $liveStatus, $offlineStatus)
        }
        else {
            Add-Result -Id 'core.health' -Group 'Core' -Name '服务状态' -Status 'WARN' `
                -Message ('聚合状态异常（live={0}, offline={1}）' -f $liveStatus, $offlineStatus) `
                -Hint '结合下面 Live Engine / Offline Worker 的结果定位'
        }
    }
    else {
        Add-Result -Id 'core.health' -Group 'Core' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 已监听，但 /api/v1/health 探测失败' -f $corePort) `
            -Hint '查看 webdata\runtime\core-api.err.log'
    }
}

$coreDbSetting = Get-Setting 'VIGORSYNC_CORE_DB'
if ($coreDbSetting) {
    $coreDb = $coreDbSetting
}
else {
    $coreDb = Join-Path $webdata 'core\core.db'
}
if (Test-Path -LiteralPath $coreDb) {
    $dbSizeKb = [math]::Round((Get-Item -LiteralPath $coreDb).Length / 1KB, 1)
    if (Test-SqliteHeader -Path $coreDb) {
        Add-Result -Id 'core.db' -Group 'Core' -Name '数据库' -Status 'PASS' `
            -Message ('SQLite 文件正常，{0} KB' -f $dbSizeKb)
    }
    else {
        Add-Result -Id 'core.db' -Group 'Core' -Name '数据库' -Status 'FAIL' `
            -Message ('文件头不是 SQLite 格式，可能已损坏：{0}' -f $coreDb) `
            -Hint '先备份，再删除该文件让 Core 重建；历史训练数据在 sessions 目录'
    }
}
elseif ($serviceUp.core) {
    Add-Result -Id 'core.db' -Group 'Core' -Name '数据库' -Status 'FAIL' `
        -Message ('Core 已运行但数据库不存在：{0}' -f $coreDb)
}
else {
    Add-Result -Id 'core.db' -Group 'Core' -Name '数据库' -Status 'SKIP' `
        -Message '数据库尚未创建（首次启动后自动生成）'
}

if (-not $serviceUp.offline) {
    if ($anyServiceUp) {
        Add-Result -Id 'offline.health' -Group 'Offline Worker' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 未监听' -f $offlinePort) `
            -Hint ('查看 webdata\runtime\offline-worker.err.log；端口占用：{0}' -f (Get-PortOwner -Port $offlinePort))
    }
    else {
        Add-Result -Id 'offline.health' -Group 'Offline Worker' -Name '服务状态' -Status 'SKIP' `
            -Message ('端口 {0} 未监听（应用未启动）' -f $offlinePort)
    }
}
else {
    $probe = Invoke-Health -Url ('http://127.0.0.1:{0}/api/v1/health' -f $offlinePort)
    if ($probe.ok) {
        $offlineStatus = 'ok'
        if ($probe.body -and $probe.body.status) { $offlineStatus = $probe.body.status }
        Add-Result -Id 'offline.health' -Group 'Offline Worker' -Name '服务状态' -Status 'PASS' `
            -Message ('健康检查正常（status={0}）' -f $offlineStatus)
    }
    else {
        Add-Result -Id 'offline.health' -Group 'Offline Worker' -Name '服务状态' -Status 'FAIL' `
            -Message ('端口 {0} 已监听，但 /api/v1/health 探测失败' -f $offlinePort) `
            -Hint '查看 webdata\runtime\offline-worker.err.log'
    }
}

$offlineData = Get-Setting 'VIGORSYNC_OFFLINE_DATA_ROOT' (Join-Path $webdata 'offline')
$offlineDb = Join-Path $offlineData 'app.db'
if (Test-Path -LiteralPath $offlineDb) {
    if (Test-SqliteHeader -Path $offlineDb) {
        Add-Result -Id 'offline.db' -Group 'Offline Worker' -Name '任务队列' -Status 'PASS' `
            -Message ('任务数据库正常：{0}' -f $offlineDb)
    }
    else {
        Add-Result -Id 'offline.db' -Group 'Offline Worker' -Name '任务队列' -Status 'FAIL' `
            -Message ('任务数据库文件头无效：{0}' -f $offlineDb) `
            -Hint '备份后删除 app.db 让服务重建；历史任务产物在 jobs 目录'
    }
}
elseif ($serviceUp.offline) {
    Add-Result -Id 'offline.db' -Group 'Offline Worker' -Name '任务队列' -Status 'FAIL' `
        -Message ('服务已运行但任务数据库不存在：{0}' -f $offlineDb)
}
else {
    Add-Result -Id 'offline.db' -Group 'Offline Worker' -Name '任务队列' -Status 'SKIP' `
        -Message '任务数据库尚未创建（首次启动后自动生成）'
}

# ---------------------------------------------------------------- 存储

$disk = Get-DiskInfo -Path $webdata
if ($disk) {
    $freeGb = [math]::Round($disk.free / 1GB, 1)
    $totalGb = [math]::Round($disk.total / 1GB, 1)
    $message = ('可用 {0} GB / 共 {1} GB' -f $freeGb, $totalGb)
    if ($disk.free -lt 5GB) {
        Add-Result -Id 'storage.disk' -Group '存储' -Name '磁盘空间' -Status 'FAIL' `
            -Message $message -Hint '至少保留 5 GB，建议 15 GB 以上用于录像和离线分析'
    }
    elseif ($disk.free -lt 15GB) {
        Add-Result -Id 'storage.disk' -Group '存储' -Name '磁盘空间' -Status 'WARN' `
            -Message $message -Hint '录像和离线产物增长较快，建议清理历史会话'
    }
    else {
        Add-Result -Id 'storage.disk' -Group '存储' -Name '磁盘空间' -Status 'PASS' -Message $message
    }
}
else {
    Add-Result -Id 'storage.disk' -Group '存储' -Name '磁盘空间' -Status 'WARN' `
        -Message ('无法读取磁盘信息：{0}' -f $webdata)
}

$sessionsDir = Get-Setting 'VIGORSYNC_SESSION_ROOT' (Join-Path $webdata 'sessions')
try {
    if (-not (Test-Path -LiteralPath $sessionsDir)) {
        New-Item -ItemType Directory -Path $sessionsDir -Force | Out-Null
    }
    if (Test-Writable -Directory $sessionsDir -Bytes 4194304) {
        Add-Result -Id 'storage.write' -Group '存储' -Name '录像写入' -Status 'PASS' `
            -Message ('4 MB 写入测试通过：{0}' -f $sessionsDir)
    }
    else {
        Add-Result -Id 'storage.write' -Group '存储' -Name '录像写入' -Status 'FAIL' `
            -Message ('写入测试失败：{0}' -f $sessionsDir) -Hint '检查目录权限或磁盘是否只读'
    }
}
catch {
    Add-Result -Id 'storage.write' -Group '存储' -Name '录像写入' -Status 'FAIL' `
        -Message ('无法写入训练数据目录：{0}' -f $sessionsDir)
}

# ---------------------------------------------------------------- 手机连接

$firewallMissing = @()
try {
    foreach ($ruleName in @('VigorSync Core TCP 8011', 'VigorSync Discovery UDP 8765')) {
        $rule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
        if (-not $rule) { $firewallMissing += $ruleName }
    }
}
catch { }

$lanAddresses = @()
try {
    $lanAddresses = @([System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
        Where-Object {
            $_.AddressFamily -eq 'InterNetwork' -and
            -not $_.IPAddressToString.StartsWith('127.')
        } |
        ForEach-Object { $_.IPAddressToString })
}
catch { }

if (-not $serviceUp.core) {
    if ($firewallMissing.Count -gt 0) {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'WARN' `
            -Message ('Core 未运行；缺少防火墙规则：{0}' -f ($firewallMissing -join '、')) `
            -Hint '安装时勾选“Allow phone access on private networks”，或手动放行 TCP 8011 / UDP 8765'
    }
    else {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'SKIP' `
            -Message 'Core 未运行，跳过手机连接检查'
    }
}
else {
    $listen = $null
    try {
        $listen = Get-NetTCPConnection -LocalPort $corePort -State Listen -ErrorAction Stop |
            Select-Object -First 1
    }
    catch { }

    $allInterfaces = $false
    if ($listen -and ($listen.LocalAddress -eq '0.0.0.0' -or $listen.LocalAddress -eq '::')) {
        $allInterfaces = $true
    }

    if (-not $allInterfaces) {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'WARN' `
            -Message ('Core 仅监听回环地址（{0}），手机无法连接' -f $listen.LocalAddress) `
            -Hint '设置 VIGORSYNC_CORE_HOST=0.0.0.0'
    }
    elseif ($firewallMissing.Count -gt 0) {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'WARN' `
            -Message ('Core 已监听，但缺少防火墙规则：{0}' -f ($firewallMissing -join '、')) `
            -Hint '手动放行 TCP 8011 和 UDP 8765，或重新运行安装程序并勾选网络访问'
    }
    elseif ($lanAddresses.Count -eq 0) {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'WARN' `
            -Message '未找到局域网 IPv4 地址，手机可能无法发现镜端'
    }
    else {
        Add-Result -Id 'mobile.link' -Group '手机连接' -Name '连接条件' -Status 'PASS' `
            -Message ('手机可通过 http://{0}:{1} 连接' -f ($lanAddresses -join ' / '), $corePort)
    }
}

# ---------------------------------------------------------------- 音频

$ttsRaw = (Get-Setting 'VIGORSYNC_TTS_ENABLED' '1').ToLower()
if (@('0', 'false', 'no', 'off') -contains $ttsRaw) {
    Add-Result -Id 'audio.tts' -Group '音频' -Name 'TTS 语音' -Status 'SKIP' `
        -Message 'TTS 已在配置中关闭'
}
else {
    try {
        $voice = New-Object -ComObject SAPI.SpVoice
        $voices = $voice.GetVoices()
        $voiceCount = $voices.Count
        $voiceNames = @()
        for ($i = 0; $i -lt $voiceCount; $i++) {
            $voiceNames += $voices.Item($i).GetDescription()
        }
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($voice)

        if ($voiceCount -eq 0) {
            Add-Result -Id 'audio.tts' -Group '音频' -Name 'TTS 语音' -Status 'FAIL' `
                -Message '系统未安装任何 SAPI 语音' `
                -Hint '在 设置 > 时间和语言 > 语音 中安装中文语音包'
        }
        else {
            $configuredVoice = Get-Setting 'VIGORSYNC_TTS_VOICE' ''
            if ($configuredVoice -and -not ($voiceNames -match [regex]::Escape($configuredVoice))) {
                Add-Result -Id 'audio.tts' -Group '音频' -Name 'TTS 语音' -Status 'WARN' `
                    -Message ('配置的语音未安装：{0}' -f $configuredVoice) `
                    -Hint ('可用语音：{0}' -f ($voiceNames -join '、'))
            }
            else {
                Add-Result -Id 'audio.tts' -Group '音频' -Name 'TTS 语音' -Status 'PASS' `
                    -Message ('可用 {0} 个语音：{1}' -f $voiceCount, ($voiceNames -join '、'))
            }
        }
    }
    catch {
        Add-Result -Id 'audio.tts' -Group '音频' -Name 'TTS 语音' -Status 'FAIL' `
            -Message '无法初始化 Windows SAPI' -Hint '检查系统语音组件是否完整'
    }
}

# ---------------------------------------------------------------- 镜端页面

if (-not $serviceUp.mirror) {
    if ($anyServiceUp) {
        Add-Result -Id 'mirror.page' -Group '镜端页面' -Name '页面访问' -Status 'FAIL' `
            -Message ('端口 {0} 未监听' -f $mirrorPort) `
            -Hint ('端口占用：{0}' -f (Get-PortOwner -Port $mirrorPort))
    }
    else {
        Add-Result -Id 'mirror.page' -Group '镜端页面' -Name '页面访问' -Status 'SKIP' `
            -Message ('端口 {0} 未监听（应用未启动）' -f $mirrorPort)
    }
}
else {
    $probe = Invoke-Health -Url ('http://127.0.0.1:{0}/' -f $mirrorPort)
    if ($probe.ok) {
        Add-Result -Id 'mirror.page' -Group '镜端页面' -Name '页面访问' -Status 'PASS' `
            -Message ('页面可访问：http://127.0.0.1:{0}' -f $mirrorPort)
    }
    else {
        Add-Result -Id 'mirror.page' -Group '镜端页面' -Name '页面访问' -Status 'FAIL' `
            -Message ('端口 {0} 已监听，但页面返回异常' -f $mirrorPort) `
            -Hint '查看 webdata\runtime\mirror.err.log'
    }
}

# ---------------------------------------------------------------- 运行日志

$runtimeDir = Join-Path $webdata 'runtime'
if (-not (Test-Path -LiteralPath $runtimeDir)) {
    Add-Result -Id 'logs.recent' -Group '运行日志' -Name '错误日志' -Status 'SKIP' `
        -Message '暂无运行日志（应用尚未启动）'
}
else {
    $recentLogs = @(Get-ChildItem -LiteralPath $runtimeDir -Filter '*.err.log' -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTime -gt (Get-Date).AddHours(-24) })
    if ($recentLogs.Count -eq 0) {
        Add-Result -Id 'logs.recent' -Group '运行日志' -Name '错误日志' -Status 'PASS' `
            -Message '近 24 小时无错误日志文件更新'
    }
    else {
        $problemLogs = @()
        foreach ($logFile in $recentLogs) {
            $tail = Get-Content -LiteralPath $logFile.FullName -Tail 200 -ErrorAction SilentlyContinue
            if ($tail -match 'Traceback|ERROR|Exception') {
                $problemLogs += $logFile.Name
            }
        }
        if ($problemLogs.Count -gt 0) {
            Add-Result -Id 'logs.recent' -Group '运行日志' -Name '错误日志' -Status 'WARN' `
                -Message ('近 24 小时存在异常记录：{0}' -f ($problemLogs -join '、')) `
                -Hint '查看 webdata\runtime 下对应日志定位具体错误'
        }
        else {
            Add-Result -Id 'logs.recent' -Group '运行日志' -Name '错误日志' -Status 'PASS' `
                -Message '近 24 小时日志未发现异常关键字'
        }
    }
}

# ---------------------------------------------------------------- 汇总输出

$counts = @{ PASS = 0; WARN = 0; FAIL = 0; SKIP = 0 }
foreach ($result in $script:Results) {
    if ($counts.ContainsKey($result.status)) {
        $counts[$result.status] = $counts[$result.status] + 1
    }
}

if ($counts.FAIL -gt 0) {
    $overall = 'FAIL'
}
elseif ($counts.WARN -gt 0) {
    $overall = 'WARN'
}
else {
    $overall = 'PASS'
}

if ($Json) {
    $payload = [pscustomobject]@{
        overall    = $overall
        checked_at = (Get-Date).ToString('o')
        app_root   = $appRoot
        webdata    = $webdata
        mode       = $(if ($isInstalled) { 'installed' } else { 'source' })
        counts     = $counts
        checks     = $script:Results
    }
    $payload | ConvertTo-Json -Depth 6
}
else {
    Write-Host ''
    Write-Host 'VigorSync 部署健康巡检' -ForegroundColor Cyan
    Write-Host ('  应用目录 : {0}' -f $appRoot)
    Write-Host ('  数据目录 : {0}' -f $webdata)
    if ($isInstalled) {
        Write-Host '  运行模式 : 安装版'
    }
    else {
        Write-Host '  运行模式 : 源码版'
    }
    Write-Host ('  检测时间 : {0}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))

    foreach ($group in (Get-CheckGroups)) {
        $items = @($script:Results | Where-Object { $_.group -eq $group })
        if ($items.Count -eq 0) { continue }
        Write-Host ''
        Write-Host $group -ForegroundColor White
        foreach ($item in $items) {
            $color = 'DarkGray'
            if ($item.status -eq 'PASS') { $color = 'Green' }
            elseif ($item.status -eq 'WARN') { $color = 'Yellow' }
            elseif ($item.status -eq 'FAIL') { $color = 'Red' }
            Write-Host ('  [{0}] {1}：{2}' -f $item.status.PadRight(4), $item.name, $item.message) -ForegroundColor $color
            if ($item.hint) {
                Write-Host ('         → {0}' -f $item.hint) -ForegroundColor DarkGray
            }
        }
    }

    Write-Host ''
    Write-Host ('汇总：{0} 通过 / {1} 警告 / {2} 失败 / {3} 跳过' -f `
            $counts.PASS, $counts.WARN, $counts.FAIL, $counts.SKIP)
    if ($counts.FAIL -gt 0) {
        Write-Host '部署检查未通过，请按提示修复后重试。' -ForegroundColor Red
    }
    elseif ($counts.WARN -gt 0) {
        Write-Host '部署检查通过，但存在需要关注的警告。' -ForegroundColor Yellow
    }
    else {
        Write-Host '部署检查全部通过。' -ForegroundColor Green
    }
}

if ($counts.FAIL -gt 0) { exit 1 }
if ($Strict -and $counts.WARN -gt 0) { exit 1 }
exit 0
