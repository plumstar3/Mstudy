# register_task.ps1 - run_nightly.ps1 を毎日 22:00 にタスクスケジューラへ登録する
# 使い方: PowerShell で rocket\auto に移動して  powershell -ExecutionPolicy Bypass -File .\register_task.ps1
# 削除:   Unregister-ScheduledTask -TaskName "rocket-auto-nightly" -Confirm:$false

$AutoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script  = Join-Path $AutoDir "run_nightly.ps1"

$action   = New-ScheduledTaskAction -Execute "powershell.exe" `
            -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$Script`"" -WorkingDirectory $AutoDir
$trigger  = New-ScheduledTaskTrigger -Daily -At "22:00"
# スリープ中なら起こす / 電源が AC でなくても動かす / 最長 10 時間で打ち切る
$settings = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
            -ExecutionTimeLimit (New-TimeSpan -Hours 10) -MultipleInstances IgnoreNew
# ログオン中だけ動かす(パスワードの保存が不要)。PC はログオンしたまま、ロックはしてよい
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive

Register-ScheduledTask -TaskName "rocket-auto-nightly" -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Description "rocket/auto 自律実験(毎日 22:00)" -Force
Write-Host "登録しました: rocket-auto-nightly(毎日 22:00)"
