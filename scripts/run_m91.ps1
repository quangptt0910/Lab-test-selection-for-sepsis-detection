<#
.SYNOPSIS
  Run the M9-1 replay batches without an agent (docs/plans/m9-1-lab-skip.md, "Running it without
  an agent").

.DESCRIPTION
  From the repo root, in a plain PowerShell:
    .\scripts\run_m91.ps1 -Batch band          # Tier 1: the 3 BAND_SKIP replays, 3 at a time
    .\scripts\run_m91.ps1 -Batch band -Jobs 2  # at most 2 at once
    .\scripts\run_m91.ps1 -Batch band_low      # the one-sided BAND_SKIP replays (side: low)
    .\scripts\run_m91.ps1 -Batch stable -Jobs 4 # Tier 2: STABLE q 0.25/0.5/0.75 and STABLE_BAND
    .\scripts\run_m91.ps1 -Status              # per config: done / running / failed / not started

  Each config runs as its own process, `uv run python -m sepsis.replay.run_policies <config>`,
  with stdout and stderr in experiments/logs/<config stem>.log (gitignored). A config whose run
  ids are all already in experiments/LOG.md is skipped, so rerunning after a crash continues
  where it stopped. The script refuses a dirty tree (untracked files are ignored), like the CLI.
  It never commits, and it writes nothing but the logs (the CLI writes the run folders and rows).
#>
param(
    [string]$Batch,
    [ValidateRange(1, 64)][int]$Jobs = 3,
    [switch]$Status
)

$ErrorActionPreference = 'Stop'

# The batches: plain lists of configs.
$Batches = [ordered]@{
    band = @(
        'configs/replay_band_025.yaml',
        'configs/replay_band_050.yaml',
        'configs/replay_band_075.yaml'
    )
    band_low = @(
        'configs/replay_band_low_025.yaml',
        'configs/replay_band_low_050.yaml',
        'configs/replay_band_low_075.yaml'
    )
    stable = @(
        'configs/replay_stable_025.yaml',
        'configs/replay_stable_050.yaml',
        'configs/replay_stable_075.yaml',
        'configs/replay_stable_band_050.yaml'
    )
}

$LogDir = 'experiments/logs'
$LogPath = 'experiments/LOG.md'

function Get-RunIds([string]$Config) {
    # The new run ids of a replay config: the values of its `policies:` mapping.
    $ids = @()
    $inPolicies = $false
    foreach ($line in Get-Content -LiteralPath $Config -Encoding utf8) {
        if ($line -match '^policies:\s*$') { $inPolicies = $true; continue }
        if ($inPolicies) {
            if ($line -match '^\s+[A-Za-z_]+:\s*([^\s#]+)') { $ids += $Matches[1]; continue }
            if ($line -match '^\s*(#.*)?$') { continue }
            break
        }
    }
    if ($ids.Count -eq 0) { throw "$Config names no run ids under policies:" }
    return $ids
}

function Get-LoggedIds {
    $logged = @{}
    if (Test-Path -LiteralPath $LogPath) {
        foreach ($line in Get-Content -LiteralPath $LogPath -Encoding utf8) {
            if ($line -match '^\|\s*([^|\s]+)\s*\|') { $logged[$Matches[1]] = $true }
        }
    }
    return $logged
}

function Test-Done([string]$Config, $Logged) {
    foreach ($id in Get-RunIds $Config) { if (-not $Logged.ContainsKey($id)) { return $false } }
    return $true
}

function Get-Stem([string]$Config) { [IO.Path]::GetFileNameWithoutExtension($Config) }

function Test-Running([string]$Config) {
    $pidFile = Join-Path $LogDir ((Get-Stem $Config) + '.pid')
    if (-not (Test-Path -LiteralPath $pidFile)) { return $false }
    $procId = [int](Get-Content -LiteralPath $pidFile -Raw)
    return $null -ne (Get-Process -Id $procId -ErrorAction SilentlyContinue)
}

function Show-Status {
    $logged = Get-LoggedIds
    foreach ($name in $Batches.Keys) {
        foreach ($config in $Batches[$name]) {
            $log = Join-Path $LogDir ((Get-Stem $config) + '.log')
            if (Test-Done $config $logged) { $state = 'done' }
            elseif (Test-Running $config) { $state = 'running' }
            elseif ((Test-Path -LiteralPath $log) -and (Select-String -LiteralPath $log -Pattern 'Traceback' -Quiet)) { $state = 'failed' }
            elseif (Test-Path -LiteralPath $log) { $state = 'stopped (no LOG row, no Traceback)' }
            else { $state = 'not started' }
            Write-Host ("[{0}] {1}: {2}" -f $name, $config, $state)
            if (Test-Path -LiteralPath $log) {
                Get-Content -LiteralPath $log -Tail 3 -Encoding utf8 | ForEach-Object { Write-Host "    $_" }
            }
        }
    }
}

if ($Status) { Show-Status; exit 0 }

if (-not $Batch) { throw "give -Batch <name> (one of: $($Batches.Keys -join ', ')) or -Status" }
if (-not $Batches.Contains($Batch)) { throw "unknown batch '$Batch'; known: $($Batches.Keys -join ', ')" }

$dirty = git status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0) { throw 'git status failed; run from the repo root' }
if ($dirty) { throw "the git tree is dirty; commit first:`n$($dirty -join "`n")" }

$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$logged = Get-LoggedIds
$queue = [System.Collections.Generic.Queue[string]]::new()
foreach ($config in $Batches[$Batch]) {
    if (-not (Test-Path -LiteralPath $config)) { throw "config $config not found" }
    if (Test-Done $config $logged) { Write-Host "skip $config (its run ids are in $LogPath)"; continue }
    $queue.Enqueue($config)
}

$running = @{}
while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($queue.Count -gt 0 -and $running.Count -lt $Jobs) {
        $config = $queue.Dequeue()
        $stem = Get-Stem $config
        $log = Join-Path $LogDir "$stem.log"
        $command = "uv run python -m sepsis.replay.run_policies `"$config`" > `"$log`" 2>&1"
        $proc = Start-Process -FilePath 'cmd.exe' -ArgumentList '/d', '/c', $command -NoNewWindow -PassThru
        $null = $proc.Handle   # keep the handle so ExitCode is readable after exit
        Set-Content -LiteralPath (Join-Path $LogDir "$stem.pid") -Value $proc.Id -Encoding ascii
        $running[$config] = $proc
        Write-Host ("start {0} (pid {1}) -> {2}" -f $config, $proc.Id, $log)
    }
    Start-Sleep -Seconds 10
    foreach ($config in @($running.Keys)) {
        $proc = $running[$config]
        if ($proc.HasExited) {
            $proc.WaitForExit()
            Write-Host ("done  {0}: exit code {1}" -f $config, $proc.ExitCode)
            Remove-Item -LiteralPath (Join-Path $LogDir ("{0}.pid" -f (Get-Stem $config))) -ErrorAction SilentlyContinue
            $running.Remove($config)
        }
    }
}
Show-Status
