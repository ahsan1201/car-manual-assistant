# Schedules the daily tip in Windows Task Scheduler.
#
#   See what would be created : powershell -ExecutionPolicy Bypass -File scripts\schedule_daily_tip.ps1 -Preview
#   Create or update it       : powershell -ExecutionPolicy Bypass -File scripts\schedule_daily_tip.ps1
#   Remove it                 : powershell -ExecutionPolicy Bypass -File scripts\schedule_daily_tip.ps1 -Remove
param([switch]$Preview, [switch]$Remove)
$ErrorActionPreference = "Stop"

$name = "Car manual daily tip"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
    "Removed: $name"
    return
}

$root = Split-Path $PSScriptRoot -Parent
$python = Join-Path $root ".venv\Scripts\pythonw.exe"   # pythonw opens no window
if (-not (Test-Path $python)) { throw "Not found: $python" }
$action = New-ScheduledTaskAction -Execute $python -Argument "-m car_manual.daily_tip" -WorkingDirectory $root

# 9:00 AM, then hourly until 9:00 PM. The extra runs only matter if the 9:00 one failed,
# for example with no Wi-Fi: once a tip is sent, every later run that day does nothing.
$trigger = New-ScheduledTaskTrigger -Daily -At "09:00"
# Local time without a UTC offset, so it stays 9:00 when the clocks change.
$trigger.StartBoundary = (Get-Date).Date.AddHours(9).ToString("yyyy-MM-ddTHH:mm:ss")
$trigger.Repetition = (New-ScheduledTaskTrigger -Once -At "09:00" `
    -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Hours 12)).Repetition

# StartWhenAvailable runs a missed job when the laptop is next on and you are signed in.
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 5)

if ($Preview) {
    "Would create : $name"
    "Runs         : $($action.Execute) $($action.Arguments)"
    "In folder    : $($action.WorkingDirectory)"
    "Starts daily : $($trigger.StartBoundary), repeats every $($trigger.Repetition.Interval) for $($trigger.Repetition.Duration)"
    "If missed    : StartWhenAvailable = $($settings.StartWhenAvailable)"
    return
}
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
"Scheduled: $name"
