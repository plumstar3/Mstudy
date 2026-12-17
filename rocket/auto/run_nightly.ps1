# run_nightly.ps1 - 自律実験モードの夜間起動スクリプト
# タスクスケジューラから毎日 22:00 に起動する(登録は register_task.ps1)。
# 1回の claude -p で「実験を1つ」だけ進め、終わるたびに使用量を確認して、続けるかを決める。
#
# 止まる条件(どれか1つ):
#   - 5時間枠の使用率が FiveHourStop 以上(使用率が取れた場合)
#   - 週の枠の使用率が WeeklyStop 以上(土曜(14:00 から) = 週のリセット前は WeeklyStopLastNight)
#   - 「session limit」「weekly limit」などの上限のメッセージが出た
#   - 新しい実験を始めない時刻 NoNewAfter を過ぎた / MaxRuns 回に達した
#   - claude が失敗した(終了コード 0 以外)が2回続いた

param(
    [double]$FiveHourStop = 0.85,          # 5時間枠のこの割合を超えたら、その実験で止める
    [double]$WeeklyStop = 0.90,            # 普段の夜: 週の枠のこの割合を超えたら止める(ユーザーの作業分を残す)
    [double]$WeeklyStopLastNight = 0.98,   # 週のリセット直前の夜はここまで使う
    [string]$LastNightDay = "Saturday",      # 週のリセット(日曜 4:00)の前の日。この日は 14:00 から起動する
    [string]$LastNightNoNewAfter = "03:45",  # 土曜: この時刻(日曜の朝)を過ぎたら新しい実験を始めない
    [string]$NoNewAfter = "06:00",         # この時刻を過ぎたら新しい実験を始めない(翌朝)
    [int]$MaxRuns = 4,
    [int]$MaxRunsLastNight = 60
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$AutoDir   = Split-Path -Parent $MyInvocation.MyCommand.Path      # ...\rocket\auto
$RocketDir = Split-Path -Parent $AutoDir                          # ...\rocket
$Night     = Get-Date -Format "yyyy-MM-dd"
$LogDir    = Join-Path $AutoDir "logs\$Night"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$OrchLog   = Join-Path $LogDir "orchestrator.log"
$Settings  = Join-Path $AutoDir "claude_settings_auto.json"

function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Add-Content -Path $OrchLog -Value $line -Encoding UTF8
}

# 新しい実験を始めない時刻(22:00 起動なので翌日の時刻)
$isLastNight = ((Get-Date).DayOfWeek.ToString() -eq $LastNightDay)
$noNew = if ($isLastNight) { $LastNightNoNewAfter } else { $NoNewAfter }
$stopAt = [datetime]::ParseExact("$((Get-Date).AddDays(1).ToString('yyyy-MM-dd')) $noNew", "yyyy-MM-dd HH:mm", $null)
$weeklyLimit = if ($isLastNight) { $WeeklyStopLastNight } else { $WeeklyStop }
$maxRunsTonight = if ($isLastNight) { $MaxRunsLastNight } else { $MaxRuns }

$claude = (Get-Command claude -ErrorAction SilentlyContinue).Source
if (-not $claude) { Log "STOP: claude コマンドが見つからない"; exit 1 }
Log "START night=$Night claude=$claude FiveHourStop=$FiveHourStop WeeklyLimit=$weeklyLimit stopAt=$stopAt isLastNight=$isLastNight maxRuns=$maxRunsTonight"
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

# claude の出力(stream-json)から、使用率と上限のメッセージを探す
function Read-Usage($outFile, $errFile) {
    $r = [ordered]@{ five_hour = $null; seven_day = $null; five_hour_reset = $null; limit_hit = $false; raw = @() }
    $lines = @()
    if (Test-Path $outFile) { $lines += Get-Content $outFile -Encoding UTF8 }
    if (Test-Path $errFile) { $lines += Get-Content $errFile -Encoding UTF8 }
    foreach ($l in $lines) {
        if ($l -match "hit your (session|weekly|usage) limit|usage limit reached|rate_limit_error") { $r.limit_hit = $true }
        if ($l -notmatch "rate_limit") { continue }
        $r.raw += $l
        try { $j = $l | ConvertFrom-Json } catch { continue }
        # 形式はバージョンで変わりうるので、よくある形を順に試す
        $info = $null
        foreach ($k in @("rate_limit_info", "rate_limits", "rateLimit")) { if ($j.PSObject.Properties.Name -contains $k) { $info = $j.$k } }
        if (-not $info) { continue }
        if ($info.status -match "rejected") { $r.limit_hit = $true }
        foreach ($win in @("five_hour", "seven_day")) {
            if ($info.PSObject.Properties.Name -contains $win) {
                $p = $info.$win.used_percentage; if ($null -ne $p) { $r[$win] = [double]$p / 100 }
            }
        }
        # Claude Code の rate_limit_event: rate_limit_info.unifiedWindows.{five_hour,seven_day}.utilization(0〜1)
        if ($info.PSObject.Properties.Name -contains "unifiedWindows") {
            foreach ($win in @("five_hour", "seven_day")) {
                $w = $info.unifiedWindows.$win
                if ($w -and $null -ne $w.utilization) { $r[$win] = [double]$w.utilization }
                if ($win -eq "five_hour" -and $w -and $w.resetsAt) { $r.five_hour_reset = [int64]$w.resetsAt }
            }
        }
        $type = $info.rateLimitType; $u = $info.utilization
        if ($type -and $null -ne $u) {
            if ($type -match "five_hour") { $r.five_hour = [double]$u }
            if ($type -match "seven_day") { $r.seven_day = [double]$u }
        }
    }
    return $r
}

$prompt = @"
You are running in autonomous experiment mode, unattended. Read and follow auto/AUTONOMOUS.md strictly (it overrides any habit of asking the user). In this run, advance exactly ONE experiment: pick it per section 2, run it, record it per section 7 (report.md, experiments_auto.md, plan_queue.md, a git commit of auto/ only), and append a short entry for this run to auto/sessions/$Night.md (create it from auto/sessions/_template.md if missing). Then stop. Write all records in Japanese.
"@

$failures = 0
$waits = 0
for ($i = 1; $i -le $maxRunsTonight; $i++) {
    if ((Get-Date) -gt $stopAt) { Log "STOP: 時刻 $noNew を過ぎた"; break }
    $out = Join-Path $LogDir ("run_{0:D2}.jsonl" -f $i)
    $err = Join-Path $LogDir ("run_{0:D2}.err.txt" -f $i)
    Log "RUN $i start"
    $cargs = @("-p", "`"$($prompt -replace '"','\"')`"",
              "--settings", "`"$Settings`"",
              "--permission-mode", "dontAsk",
              "--permission-prompts", "none",
              "--output-format", "stream-json", "--verbose")
    $p = Start-Process -FilePath $claude -ArgumentList $cargs -WorkingDirectory $RocketDir `
         -RedirectStandardOutput $out -RedirectStandardError $err -NoNewWindow -Wait -PassThru
    $u = Read-Usage $out $err
    Log ("RUN $i end exit={0} five_hour={1} seven_day={2} limit_hit={3}" -f $p.ExitCode, $u.five_hour, $u.seven_day, $u.limit_hit)
    if ($u.raw.Count -gt 0) { $u.raw | Select-Object -Last 3 | ForEach-Object { Log "  rate_limit line: $_" } }

    if ($null -ne $u.seven_day -and $u.seven_day -ge $weeklyLimit) { Log "STOP: 週の枠 $($u.seven_day) >= $weeklyLimit"; break }
    if ($null -ne $u.five_hour -and $u.five_hour -ge $FiveHourStop) {
        if ($isLastNight -and $u.five_hour_reset) {
            $resume = [DateTimeOffset]::FromUnixTimeSeconds($u.five_hour_reset).LocalDateTime.AddMinutes(3)
            if ($resume -le (Get-Date)) { $resume = (Get-Date).AddMinutes(15) }
            $waits++
            if ($waits -gt 6) { Log "STOP: 回復待ちが6回を超えた"; break }
            if ($resume -lt $stopAt) {
                Log "WAIT: 5時間枠 $($u.five_hour) >= $FiveHourStop、回復($resume)まで待って再開"
                Start-Sleep -Seconds ([int][Math]::Max(0, ($resume - (Get-Date)).TotalSeconds))
                $failures = 0
                continue
            }
        }
        Log "STOP: 5時間枠 $($u.five_hour) >= $FiveHourStop"; break
    }
    if ($u.limit_hit) { Log "STOP: 上限のメッセージを検知"; break }
    if ($p.ExitCode -ne 0) { $failures++ } else { $failures = 0 }
    if ($failures -ge 2) { Log "STOP: claude の失敗が2回続いた"; break }
}
if ($i -gt $maxRunsTonight) { Log "STOP: MaxRuns $maxRunsTonight 回に達した" }

# 止まった理由をセッションメモの末尾に書く(claude を使わない)
$memo = Join-Path $AutoDir "sessions\$Night.md"
$reason = (Get-Content $OrchLog -Encoding UTF8 | Select-String "STOP:" | Select-Object -Last 1)
$text = "`n## 起動スクリプトの記録`n- 終了: $(Get-Date -Format 'yyyy-MM-dd HH:mm')`n- 理由: $reason`n- ログ: auto/logs/$Night/`n"
Add-Content -Path $memo -Value $text -Encoding UTF8
[Win32.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null   # ES_CONTINUOUS
Log "END"
