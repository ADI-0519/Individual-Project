[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$LinuxRunnerPath,
    [Parameter(Mandatory = $true)][string]$RunDirectory,
    [ValidateSet('Ubuntu')][string]$Distribution = 'Ubuntu'
)

# A current-user Windows service owns the hidden worker, independently of the
# calling terminal. No execution policy, credentials or scheduled task changes.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($LinuxRunnerPath -notmatch '^/home/adirj/kcl-latent-probes-runs/behavior_qualification_v2_[A-Za-z0-9_/-]+\.sh$') {
    throw 'Expected a literal runner in the dedicated native qualification directory.'
}
$nativeBase = Join-Path $env:LOCALAPPDATA 'BehaviorQualificationDurable'
$RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
$basePrefix = [IO.Path]::GetFullPath($nativeBase).TrimEnd('\') + '\'
if (-not $RunDirectory.StartsWith($basePrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'The control directory must be inside the current-user qualification directory.'
}
if (Test-Path -LiteralPath $RunDirectory) { throw 'Control directory already exists; preserve it.' }
[void][IO.Directory]::CreateDirectory($RunDirectory)
$utf8 = New-Object Text.UTF8Encoding($false)
Copy-Item -LiteralPath $PSCommandPath -Destination (Join-Path $RunDirectory 'launcher.ps1')
$config = [ordered]@{
    schema = 'behavior-qualification-durable-v2'
    created_at = [DateTime]::UtcNow.ToString('o')
    run_directory = $RunDirectory
    linux_runner_path = $LinuxRunnerPath
    distribution = $Distribution
    launcher_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    model_calls_by_launcher = 0
    execution_policy_changed = $false
}
[IO.File]::WriteAllText((Join-Path $RunDirectory 'config.json'), ($config | ConvertTo-Json) + "`n", $utf8)

$worker = @'
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$directory = '__DIRECTORY__'
$utf8 = New-Object Text.UTF8Encoding($false)
function Save-Receipt([string]$Name, $Value) {
    [IO.File]::WriteAllText((Join-Path $directory $Name), ($Value | ConvertTo-Json -Depth 12) + "`n", $utf8)
}
$config = Get-Content -LiteralPath (Join-Path $directory 'config.json') -Raw | ConvertFrom-Json
Save-Receipt 'started.json' @{ at = [DateTime]::UtcNow.ToString('o'); pid = $PID }
$process = New-Object Diagnostics.Process
$process.StartInfo.FileName = Join-Path $env:WINDIR 'System32/wsl.exe'
$process.StartInfo.Arguments = '--distribution ' + $config.distribution + ' --exec /bin/bash ' + $config.linux_runner_path
$process.StartInfo.UseShellExecute = $false
$process.StartInfo.CreateNoWindow = $true
$process.StartInfo.RedirectStandardOutput = $true
$process.StartInfo.RedirectStandardError = $true
$outStream = $null
$errStream = $null
try {
    $outStream = [IO.File]::Open((Join-Path $directory 'stdout.log'), [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $errStream = [IO.File]::Open((Join-Path $directory 'stderr.log'), [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    [void]$process.Start()
    Save-Receipt 'wsl_started.json' @{ at = [DateTime]::UtcNow.ToString('o'); pid = $process.Id }
    $copyOut = $process.StandardOutput.BaseStream.CopyToAsync($outStream)
    $copyErr = $process.StandardError.BaseStream.CopyToAsync($errStream)
    while (-not $process.WaitForExit(5000)) {
        Save-Receipt 'heartbeat.json' @{ at = [DateTime]::UtcNow.ToString('o'); pid = $PID; wsl_pid = $process.Id }
    }
    $process.WaitForExit()
    [void]$copyOut.GetAwaiter().GetResult()
    [void]$copyErr.GetAwaiter().GetResult()
    Save-Receipt 'finished.json' @{ at = [DateTime]::UtcNow.ToString('o'); exit_code = $process.ExitCode }
} catch {
    Save-Receipt 'failure.json' @{ at = [DateTime]::UtcNow.ToString('o'); error = $_.Exception.Message }
    throw
} finally {
    if ($null -ne $outStream) { $outStream.Dispose() }
    if ($null -ne $errStream) { $errStream.Dispose() }
    $process.Dispose()
}
'@
$worker = $worker.Replace('__DIRECTORY__', $RunDirectory.Replace("'", "''"))
[IO.File]::WriteAllText((Join-Path $RunDirectory 'worker.txt'), $worker, $utf8)
$encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($worker))
$executable = Join-Path $env:WINDIR 'System32/WindowsPowerShell/v1.0/powershell.exe'
$commandLine = '"' + $executable + '" -NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand ' + $encoded
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
    ShowWindow = [uint16]0
    CreateFlags = [uint32]150994944
}
$created = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $commandLine; CurrentDirectory = $RunDirectory; ProcessStartupInformation = $startup
}
$registration = @{
    at = [DateTime]::UtcNow.ToString('o'); return_value = [int]$created.ReturnValue
    worker_pid = [int]$created.ProcessId; action_window_style = 'Hidden'
    execution_policy_changed = $false
}
[IO.File]::WriteAllText((Join-Path $RunDirectory 'registration.json'), ($registration | ConvertTo-Json) + "`n", $utf8)
if ($created.ReturnValue -ne 0) { throw ('Worker creation failed: ' + $created.ReturnValue) }
$registration | ConvertTo-Json
