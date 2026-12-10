# End-to-end dictation test: a headless daemon (no shortcuts, overlay or sounds, its
# own data folder and IPC pipe, so it runs next to your real Fluss) plays a WAV as
# the microphone, dictates it, and prints what it "typed" (into a file).
#
#   powershell -File scripts\e2e.ps1 -Model cohere-transcribe-2-nano -Wav speech.wav -Mode free -Seconds 20
#   powershell -File scripts\e2e.ps1 -Model phonon-2.5-en -Wav speech.wav -Mode hold -Seconds 12 -Release
#
# Models and runtimes are shared with your installed Fluss (folder junctions), so
# install the model there first (or: target\debug\fluss-daemon.exe --install <model>).
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [Parameter(Mandatory = $true)][string]$Wav,
    [ValidateSet("hold", "free")][string]$Mode = "hold",
    [double]$Seconds = 10,
    [string]$Language = "en",
    [switch]$Release,
    [switch]$KeepLog
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $root ($(if ($Release) { "target\release" } else { "target\debug" }))
$wavPath = (Resolve-Path $Wav).Path
$home_ = Join-Path $env:TEMP "fluss-e2e"
New-Item -ItemType Directory -Force $home_ | Out-Null
$real = Join-Path $env:LOCALAPPDATA "Fluss"
foreach ($d in "models", "runtime") {
    $link = Join-Path $home_ $d
    if (-not (Test-Path $link)) {
        New-Item -ItemType Directory -Force (Join-Path $real $d) | Out-Null
        New-Item -ItemType Junction -Path $link -Target (Join-Path $real $d) | Out-Null
    }
}
@"
[general]
onboarded = true
autostart = false
sounds = false
check_updates = false
[model]
id = "$Model"
residency = "always"
language = "$Language"
[audio]
device = 'file:$wavPath'
keep_mic_open = false
"@ | Set-Content -Encoding utf8 (Join-Path $home_ "config.toml")
$sink = Join-Path $home_ "sink.txt"
Remove-Item -ErrorAction SilentlyContinue $sink, (Join-Path $home_ "logs\fluss-daemon.log")

$env:FLUSS_HOME = $home_
$env:FLUSS_HEADLESS = "1"
$env:FLUSS_TEST_SINK = $sink
$env:FLUSS_LOG = "debug"
$cli = Join-Path $bin "fluss.exe"
$daemon = Start-Process (Join-Path $bin "fluss-daemon.exe") -ArgumentList "--background" -PassThru -WindowStyle Hidden
try {
    $deadline = (Get-Date).AddSeconds(120)
    do {
        Start-Sleep -Milliseconds 300
        $st = & $cli status --json 2>$null | ConvertFrom-Json -ErrorAction SilentlyContinue
    } until (($st -and $st.model.phase -eq "ready") -or (Get-Date) -gt $deadline)
    if (-not $st -or $st.model.phase -ne "ready") { throw "model did not load: $($st.model.phase) $($st.model.error)" }
    Write-Host "model ready on $($st.model.device)" -ForegroundColor DarkGray
    $hf = if ($Mode -eq "free") { "true" } else { "false" }
    # (Windows PowerShell drops bare inner quotes when calling a program.)
    & $cli ipc dictation.start ('{"hands_free": ' + $hf + '}' -replace '"', '\"') | Out-Null
    Start-Sleep -Milliseconds ([int]($Seconds * 1000))
    $stop = Get-Date
    & $cli ipc dictation.stop | Out-Null
    do {
        Start-Sleep -Milliseconds 50
        $st = & $cli status --json 2>$null | ConvertFrom-Json
    } until ($st.phase -eq "idle" -or ((Get-Date) - $stop).TotalSeconds -gt 60)
    $ms = [int]((Get-Date) - $stop).TotalMilliseconds
    Write-Host "typed ($ms ms after stop):" -ForegroundColor DarkYellow
    if (Test-Path $sink) { Get-Content -Raw $sink } else { Write-Host "(nothing)" }
    if ($KeepLog) {
        Write-Host "log: $(Join-Path $home_ 'logs\fluss-daemon.log')"
    } else {
        Select-String -Path (Join-Path $home_ "logs\fluss-daemon.log") -Pattern "turn ended|seam:|session \d+ (started|finished)|ERROR|WARN" |
            ForEach-Object { $_.Line -replace '^\S+ ', '' }
    }
} finally {
    & $cli ipc daemon.quit 2>$null | Out-Null
    Start-Sleep -Milliseconds 500
    if (-not $daemon.HasExited) { Stop-Process -Id $daemon.Id -Force }
    Remove-Item Env:FLUSS_HOME, Env:FLUSS_HEADLESS, Env:FLUSS_TEST_SINK, Env:FLUSS_LOG
}
