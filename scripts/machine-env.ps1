# 读取 config\machine.env 并注入当前 PowerShell 进程的环境变量。
# 已有环境变量优先；解析规则与 apps\desktop\env_file.py 保持一致。
function Import-VigorSyncMachineEnv {
    param(
        [string]$ProjectRoot,
        [switch]$Override
    )

    $candidates = @()
    if ($env:VIGORYSYNC_ENV_FILE) {
        $candidates += $env:VIGORYSYNC_ENV_FILE
    }
    else {
        $candidates += Join-Path $ProjectRoot "config\machine.env"
        if ($env:LOCALAPPDATA) {
            $candidates += Join-Path $env:LOCALAPPDATA "VigorSync\config\machine.env"
        }
    }

    foreach ($candidate in $candidates) {
        if (-not (Test-Path -LiteralPath $candidate)) {
            continue
        }
        $applied = 0
        $skipped = 0
        foreach ($raw in (Get-Content -LiteralPath $candidate -Encoding utf8)) {
            $line = $raw.Trim()
            if (-not $line -or $line.StartsWith("#")) {
                continue
            }
            if ($line.StartsWith("export ")) {
                $line = $line.Substring(7).Trim()
            }
            $index = $line.IndexOf("=")
            if ($index -lt 1) {
                continue
            }
            $key = $line.Substring(0, $index).Trim()
            $value = $line.Substring($index + 1).Trim()
            if ($value.Length -ge 2 -and
                $value.StartsWith('"') -and $value.EndsWith('"')) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            elseif ($value.Length -ge 2 -and
                $value.StartsWith("'") -and $value.EndsWith("'")) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            if (-not $key -or ($key -notmatch '^[A-Za-z_][A-Za-z0-9_]*$')) {
                continue
            }
            if (-not $Override -and (Test-Path -Path "Env:$key")) {
                $skipped++
                continue
            }
            Set-Item -Path "Env:$key" -Value $value
            $applied++
        }
        Write-Host "machine.env $candidate：注入 $applied 项，保留已有环境变量 $skipped 项"
        return
    }
}
