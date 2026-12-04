param(
    [Parameter(Mandatory = $true)]
    [string]$ItemsBase64,
    [int]$Rate = 0,
    [double]$Volume = 1.0,
    [string]$Voice = ""
)

$ErrorActionPreference = "Stop"

Add-Type -AssemblyName System.Speech

$payloadJson = [Text.Encoding]::UTF8.GetString(
    [Convert]::FromBase64String($ItemsBase64)
)
$items = @($payloadJson | ConvertFrom-Json)
if ($items.Count -eq 0) {
    throw "No speech items were provided."
}

$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    if (-not [string]::IsNullOrWhiteSpace($Voice)) {
        $synth.SelectVoice($Voice)
    }
    $synth.Rate = [Math]::Max(-10, [Math]::Min(10, $Rate))
    $synth.Volume = [Math]::Max(
        0,
        [Math]::Min(100, [int][Math]::Round($Volume * 100))
    )

    foreach ($item in $items) {
        $targetPath = [string]$item.path
        if ([string]::IsNullOrWhiteSpace($targetPath)) {
            throw "A speech item is missing its output path."
        }
        if (-not [IO.Path]::IsPathRooted($targetPath)) {
            throw "Speech output paths must be absolute."
        }
        $targetDirectory = [IO.Path]::GetDirectoryName($targetPath)
        if ($targetDirectory) {
            [IO.Directory]::CreateDirectory($targetDirectory) | Out-Null
        }

        $synth.SetOutputToWaveFile($targetPath)
        try {
            $synth.Speak([string]$item.text)
        }
        finally {
            $synth.SetOutputToNull()
        }
    }
}
finally {
    $synth.Dispose()
}
