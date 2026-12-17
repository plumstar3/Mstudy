# register_task.ps1 - run_nightly.ps1 を日〜金 22:00、土 14:00 にタスクスケジューラへ登録する
# 使い方: PowerShell で rocket\auto に移動して  powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# 削除:   Unregister-ScheduledTask -TaskName "rocket-auto-nightly" -Confirm:$false

$AutoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script  = Join-Path $AutoDir "run_nightly.ps1"

$action   = New-ScheduledTaskAction -Execute "powershell.exe" `
            -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Script`"" -WorkingDirectory $AutoDir
$trigNight = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Sunday,Monday,Tuesday,Wednesday,Thursday,Friday -At "22:00"
$trigSat   = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At "14:00"
# スリープ中なら起こす / 電源が AC でなくても動かす / 最長 15 時間で打ち切る(土曜 14:00〜日曜 3:45 + 最後の実験)
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
            -ExecutionTimeLimit (New-TimeSpan -Hours 15) -MultipleInstances IgnoreNew
# ログオン中だけ動かす(パスワードの保存が不要)。PC はログオンしたまま、ロックはしてよい
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive

Register-ScheduledTask -TaskName "rocket-auto-nightly" -Action $action -Trigger @($trigNight, $trigSat) `
    -Settings $settings -Principal $principal -Description "rocket/auto 自律実験(日〜金 22:00、土 14:00)" -Force
Write-Host "登録しました: rocket-auto-nightly(日〜金 22:00、土 14:00)"
