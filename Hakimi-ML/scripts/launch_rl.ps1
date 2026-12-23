param(
    [string]$Preset = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$MLRoot = 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
$ExePath = 'C:\XboxGames\Brotato\Brotato.exe'
$RuntimeCfg = Join-Path $MLRoot 'runtime_config.json'
$NoTexPck = Join-Path $MLRoot 'no_textures.pck'
$UserCfg = Join-Path $env:APPDATA 'Brotato\hakimi_ml.json'

function Stop-XboxBrotatoOnly {
    $xbox = @(Get-CimInstance Win32_Process -Filter "Name='Brotato.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith('C:\XboxGames\Brotato\', [System.StringComparison]::OrdinalIgnoreCase)
    })
    foreach ($p in $xbox) {
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
    if ($xbox.Count -gt 0) {
        Write-Host ("[清理] 已安全关闭 {0} 个工程版 Brotato 进程（未触碰 Steam 版）。" -f $xbox.Count) -ForegroundColor Yellow
    }
}

function Restore-MLRuntimeState {
    if (Test-Path $RuntimeCfg) {
        try {
            $raw = Get-Content $RuntimeCfg -Raw -Encoding UTF8
            $cfg = $raw | ConvertFrom-Json
            if ($null -ne $cfg) {
                $cfg.enabled = $false
                $json = $cfg | ConvertTo-Json -Depth 10
                [System.IO.File]::WriteAllText($RuntimeCfg, $json + "`n", [System.Text.UTF8Encoding]::new($false))
            }
        } catch {
            Write-Warning ("恢复 runtime_config.json 失败: {0}" -f $_)
        }
    }
    if (Test-Path $UserCfg) {
        Remove-Item $UserCfg -Force -ErrorAction SilentlyContinue
    }
    $wpRoot = Join-Path $MLRoot 'worker_profiles'
    if (Test-Path $wpRoot) {
        Get-ChildItem -Path $wpRoot -Filter 'hakimi_ml.json' -Recurse -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    }
    Write-Host '[清理] 已恢复 runtime_config.json enabled=false 并清理隔离配置。' -ForegroundColor DarkGray
}

function Read-IntDefault([string]$Prompt, [int]$Default, [int]$Min, [int]$Max) {
    $raw = Read-Host ("{0} [默认 {1}]" -f $Prompt, $Default)
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return $Default
    }
    $val = 0
    if ([int]::TryParse($raw.Trim(), [ref]$val)) {
        return [math]::Min($Max, [math]::Max($Min, $val))
    }
    return $Default
}

function Read-DoubleDefault([string]$Prompt, [double]$Default, [double]$Min, [double]$Max) {
    $raw = Read-Host ("{0} [默认 {1}]" -f $Prompt, $Default)
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return $Default
    }
    $val = 0.0
    if ([double]::TryParse($raw.Trim(), [System.Globalization.NumberStyles]::Float, [System.Globalization.CultureInfo]::InvariantCulture, [ref]$val)) {
        return [math]::Min($Max, [math]::Max($Min, $val))
    }
    return $Default
}

$d6Count = 0
$d6Dir = Join-Path $MLRoot 'data_rl\replay'
if (Test-Path $d6Dir) {
    $d6Count = @(Get-ChildItem -Path $d6Dir -Filter '*.jsonl' -Recurse -ErrorAction SilentlyContinue).Count
}
$d8Count = 0
$d8Dir = Join-Path $MLRoot 'data_rl\replay_d8'
if (Test-Path $d8Dir) {
    $d8Count = @(Get-ChildItem -Path $d8Dir -Filter '*.jsonl' -Recurse -ErrorAction SilentlyContinue).Count
}

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host '   Hakimi-ML 土豆兄弟 AlphaArk+Dyna 离线->在线强化学习启动器' -ForegroundColor Cyan
Write-Host '   异步双工: CPU常驻多开实机 + RX 9070 XT 世界模型模拟推演 + 5集成热更新' -ForegroundColor DarkCyan
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host ("当前已累计回放: Danger 6 = {0} 个文件 | Danger 8 = {1} 个文件" -f $d6Count, $d8Count)
Write-Host ''
Write-Host '  [1] 边玩边训（推荐，直接回车） : 4 并发 × 6x | Danger 6 | 10 轮×12 局 (~1 GB 显存)'
Write-Host '  [2] 挂机全速（离开电脑/通宵）   : 6 并发 × 6x | Danger 6 | 25 轮×16 局 (~2 GB 显存, 高吞吐不抢核)'
Write-Host '  [3] 海克斯污染挑战（Danger 8）  : 6 并发 × 6x | Danger 8 | 15 轮×12 局 (独立经验池)'
Write-Host '  [4] 自定义参数'
Write-Host ''

$choice = $Preset.Trim()
if ([string]::IsNullOrWhiteSpace($choice)) {
    $rawChoice = Read-Host '请选择模式编号 [1-4，默认 1]'
    $choice = if ($null -eq $rawChoice) { '1' } else { $rawChoice.Trim() }
    if ([string]::IsNullOrWhiteSpace($choice)) {
        $choice = '1'
    }
}

$workers = 4
$timeScale = 6.0
$danger = 6
$rounds = 10
$runsPerRound = 12
$dynaSimRuns = 200

switch ($choice) {
    '1' {
        $workers = 4; $timeScale = 6.0; $danger = 6; $rounds = 10; $runsPerRound = 12; $dynaSimRuns = 200
    }
    '2' {
        $workers = 6; $timeScale = 6.0; $danger = 6; $rounds = 25; $runsPerRound = 16; $dynaSimRuns = 200
    }
    '3' {
        $workers = 6; $timeScale = 6.0; $danger = 8; $rounds = 15; $runsPerRound = 12; $dynaSimRuns = 0
    }
    '4' {
        $workers = Read-IntDefault '并发 Worker 数 (1-12)' 6 1 12
        $danger = Read-IntDefault '目标难度 Danger (5-8)' 6 5 8
        $rounds = Read-IntDefault '在线自进化轮数 Rounds' 15 1 100
        $runsPerRound = Read-IntDefault '每轮采集局数 Runs/Round' 12 1 100
        $timeScale = Read-DoubleDefault '物理加速倍率 TimeScale (1-20)' 6.0 1.0 20.0
        $dynaSimRuns = Read-IntDefault '每轮 Dyna 模拟推演局数 (0=关闭)' 200 0 2000
    }
    default {
        Write-Host ("未知选项 '{0}'，自动使用默认模式 [1] 边玩边训。" -f $choice) -ForegroundColor Yellow
        $choice = '1'
    }
}

if ($danger -eq 8) {
    $replayDir = 'data_rl/replay_d8'
    $outDir = 'checkpoints_rl_d8'
    $warmstartTarget = 32
} else {
    $replayDir = 'data_rl/replay'
    $outDir = 'checkpoints_rl'
    $warmstartTarget = 48
}

if (-not (Test-Path $NoTexPck)) {
    Write-Host '[准备] 未检测到 no_textures.pck，正在自动生成 1x1 假贴图覆盖包...' -ForegroundColor Yellow
    if (-not $DryRun) {
        Push-Location $MLRoot
        try {
            & python scripts/build_no_textures_pck.py
            if ($LASTEXITCODE -ne 0) {
                throw "build_no_textures_pck.py 失败 (exit=$LASTEXITCODE)"
            }
        } finally {
            Pop-Location
        }
    }
}

$pyArgs = @(
    '-u', 'scripts/rl_loop.py',
    '--async-pipeline',
    '--train-on-start',
    '--replay-dir', $replayDir,
    '--out-dir', $outDir,
    '--exe', $ExePath,
    '--workers', "$workers",
    '--time-scale', ($timeScale.ToString([System.Globalization.CultureInfo]::InvariantCulture)),
    '--fast-headless',
    '--danger', "$danger",
    '--warmstart-target', "$warmstartTarget",
    '--warmstart-epochs', '35',
    '--rounds', "$rounds",
    '--runs-per-round', "$runsPerRound",
    '--round-epochs', '35',
    '--d-model', '128',
    '--n-layers', '2',
    '--n-heads', '4',
    '--ensemble-size', '5',
    '--dropout', '0.25',
    '--weight-decay', '0.02',
    '--patience', '3',
    '--lr', '2e-4',
    '--batch-size', '256',
    '--ucb-beta', '0.15',
    '--policy-device', 'cpu',
    '--gpu-resident',
    '--dyna-sim-runs', "$dynaSimRuns",
    '--dyna-pessimism', '0.50',
    '--dyna-sim-weight', '0.35',
    '--dyna-wm-refresh', '2',
    '--temp-start', '0.04',
    '--temp-end', '0.02',
    '--eps-start', '0.04',
    '--eps-end', '0.02',
    '--watchdog-sec', '75'
)

$logDir = Join-Path $MLRoot 'logs'
$logFile = Join-Path $logDir ("train_{0}_d{1}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'), $danger)

Write-Host ''
Write-Host ("[启动配置] 模式={0} | workers={1} | time_scale={2}x | danger={3} | rounds={4}x{5}" -f $choice, $workers, $timeScale, $danger, $rounds, $runsPerRound) -ForegroundColor Green
Write-Host ("[命令预览] python {0}" -f ($pyArgs -join ' ')) -ForegroundColor DarkGray
Write-Host ("[日志路径] {0}" -f $logFile) -ForegroundColor DarkCyan
Write-Host ''

if ($DryRun) {
    Write-Host '[DryRun] 校验完成，未启动游戏进程。' -ForegroundColor Cyan
    exit 0
}

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$gppRunning = @(Get-Process -Name 'GamePPLite' -ErrorAction SilentlyContinue)
if ($gppRunning.Count -gt 0) {
    Write-Host '[提示] 检测到游戏加加 (GamePPLite) 正在运行，其 GPP64.dll 注入无渲染窗口会白吃约 48% CPU。建议把 C:\XboxGames\Brotato\Brotato.exe 加入屏蔽名单或关闭游戏内监控。' -ForegroundColor Yellow
}
Stop-XboxBrotatoOnly
Write-Host '[准备] 正在打包最新工程版 Mod...' -ForegroundColor DarkCyan
& python 'C:\XboxGames\Brotato\mods-src\build_mod.py'
if ($LASTEXITCODE -ne 0) {
    throw "build_mod.py 打包失败 (exit=$LASTEXITCODE)"
}

Push-Location $MLRoot
$prevEap = $ErrorActionPreference
$logWriter = [System.IO.StreamWriter]::new($logFile, $false, [System.Text.UTF8Encoding]::new($false))
$logWriter.AutoFlush = $true
try {
    $ErrorActionPreference = 'Continue'
    & python @pyArgs 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        $logWriter.WriteLine($line)
    }
    $exitCode = $LASTEXITCODE
    Write-Host ''
    if ($exitCode -eq 0) {
        Write-Host '[完成] 本轮训练已顺利结束！' -ForegroundColor Green
    } else {
        Write-Host ("[结束] 训练退出码: {0}" -f $exitCode) -ForegroundColor Yellow
    }
} finally {
    $ErrorActionPreference = $prevEap
    if ($null -ne $logWriter) { $logWriter.Dispose() }
    Pop-Location
    Stop-XboxBrotatoOnly
    Restore-MLRuntimeState
}

if ([string]::IsNullOrWhiteSpace($Preset)) {
    Write-Host ''
    [void](Read-Host '按回车键关闭窗口')
}
