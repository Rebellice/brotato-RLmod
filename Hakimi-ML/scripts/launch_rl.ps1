param(
    [string]$Preset = '',
    [switch]$DryRun,
    [switch]$CLI
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_WAIT_POLICY = 'PASSIVE'
$env:KMP_BLOCKTIME = '0'

$MLRoot = 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
$GuiScript = Join-Path $MLRoot 'scripts\launcher_gui.py'
if ((-not $CLI) -and (-not $DryRun) -and [string]::IsNullOrWhiteSpace($Preset) -and (Test-Path $GuiScript)) {
    $pyw = (Get-Command pythonw.exe -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    $launcherExe = if ($pyw) { $pyw } else { (Get-Command python.exe -ErrorAction Stop | Select-Object -First 1).Source }
    Start-Process -FilePath $launcherExe -ArgumentList @($GuiScript) -WorkingDirectory $MLRoot
    exit 0
}
$ExePath = 'C:\XboxGames\Brotato\Brotato.exe'
$RuntimeCfg = Join-Path $MLRoot 'runtime_config.json'
$NoTexPck = Join-Path $MLRoot 'no_textures.pck'
$UserCfg = Join-Path $env:APPDATA 'Brotato\hakimi_ml.json'
$NoHexReplayDir = Join-Path $MLRoot 'data_rl\replay_nohex_pasha'
$NoHexOutDir = Join-Path $MLRoot 'checkpoints_rl_nohex'
$NoHexBestCkpt = Join-Path $NoHexOutDir 'rl_agent_best.pt'
$Stage1TargetRuns = 150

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

function Get-CompletedRunsBatch([array]$Specs) {
    # Single stdlib-only Python invocation (zero torch import, 64 KB tail scan).
    $results = @()
    foreach ($s in $Specs) { $results += 0 }
    $fastScript = Join-Path $MLRoot 'scripts\fast_count_runs.py'
    if (-not (Test-Path $fastScript)) {
        return $results
    }
    try {
        $pairs = @($Specs | ForEach-Object { "{0}|{1}" -f $_.Dir, $_.Danger })
        $rawOut = & python $fastScript @pairs 2>$null
        if ($null -ne $rawOut) {
            $parts = ("$rawOut").Trim().Split(',')
            for ($i = 0; $i -lt [math]::Min($parts.Length, $Specs.Count); $i++) {
                $n = 0
                if ([int]::TryParse($parts[$i].Trim(), [ref]$n)) {
                    $results[$i] = $n
                }
            }
        }
    } catch {
    }
    return $results
}

function Ensure-NoTexPck {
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
}

$counts = Get-CompletedRunsBatch @(
    @{ Dir = $NoHexReplayDir; Danger = 6 },
    @{ Dir = (Join-Path $MLRoot 'data_rl\replay'); Danger = 6 },
    @{ Dir = (Join-Path $MLRoot 'data_rl\replay_d8'); Danger = 8 }
)
$noHexCompleted = $counts[0]
$d6Count = $counts[1]
$d8Count = $counts[2]
$hasNoHexCkpt = if (Test-Path $NoHexBestCkpt) { '已就绪' } else { '未生成' }

Write-Host ''
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host '   Hakimi-ML 土豆兄弟 两阶段课程学习 RL 启动器' -ForegroundColor Cyan
Write-Host '   阶段1: 关海克斯 + 纯 Pasha 示范采满 150 局并预训练 6D 底座' -ForegroundColor DarkCyan
Write-Host '   阶段2: 开海克斯 + 撤掉 Pasha + 底座热启动微调 + Dyna 推演' -ForegroundColor DarkCyan
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host ("当前进度: 阶段1(无海克斯Pasha) = {0}/{1} 局 [底座:{2}] | 阶段2(海克斯D6) = {3} 局 | 海克斯D8 = {4} 局" -f $noHexCompleted, $Stage1TargetRuns, $hasNoHexCkpt, $d6Count, $d8Count)
Write-Host ''
Write-Host '  [1] 阶段1 · 无海克斯 + 纯 Pasha（默认，直接回车） : 6 并发 × 6x | Danger 6 | 断点续采至 150 局 + 自动预训练底座'
Write-Host '  [2] 阶段2 · 开海克斯 + 撤掉 Pasha 自进化         : 8 并发(独享物理核) × 显卡推理 | Danger 6 | 25 轮×48 局'
Write-Host '  [3] 阶段2 · 边玩边训（轻量版）                   : 4 并发低优先级 × 显卡推理 | Danger 6 | 10 轮×24 局 (~28% CPU)'
Write-Host '  [4] 海克斯污染挑战（Danger 8）                   : 8 并发(独享物理核) × 显卡推理 | Danger 8 | 15 轮×32 局 (独立经验池)'
Write-Host '  [5] 自定义参数'
Write-Host ''

$choice = $Preset.Trim()
if ([string]::IsNullOrWhiteSpace($choice)) {
    $rawChoice = Read-Host '请选择模式编号 [1-5，默认 1]'
    $choice = if ($null -eq $rawChoice) { '1' } else { $rawChoice.Trim() }
    if ([string]::IsNullOrWhiteSpace($choice)) {
        $choice = '1'
    }
}

$logDir = Join-Path $MLRoot 'logs'
$stageCommands = @()
$stageLabels = @()
$logTag = 'd6'

if ($choice -notin @('1', '2', '3', '4', '5')) {
    Write-Host ("未知选项 '{0}'，自动使用默认模式 [1]。" -f $choice) -ForegroundColor Yellow
    $choice = '1'
}

switch ($choice) {
    '1' {
        $workers = 6; $timeScale = 6.0; $danger = 6
        $needRuns = [math]::Max(0, $Stage1TargetRuns - $noHexCompleted)
        $logTag = 'stage1_nohex_pasha'
        if ($needRuns -gt 0) {
            $collectArgs = @(
                '-u', 'scripts/start_collect.py',
                '--port', '18765',
                '--time-scale', ($timeScale.ToString([System.Globalization.CultureInfo]::InvariantCulture)),
                '--danger', "$danger",
                '--mode', 'pasha',
                '--epsilon', '0.0',
                '--temperature', '0.0',
                '--data-dir', 'data_rl/replay_nohex_pasha',
                '--max-runs', "$needRuns",
                '--exe', $ExePath,
                '--workers', "$workers",
                '--fast-headless',
                '--no-hextech',
                '--watchdog-sec', '75'
            )
            $stageLabels += "阶段1-采集: 无海克斯纯 Pasha 还需 $needRuns 局（目标 $Stage1TargetRuns 局）"
            $stageCommands += ,$collectArgs
        } else {
            Write-Host ("[跳过采集] 阶段1已完成 {0}/{1} 局，直接进入底座预训练。" -f $noHexCompleted, $Stage1TargetRuns) -ForegroundColor Green
        }
        $trainArgs = @(
            '-u', 'scripts/train_rl.py',
            '--episodes-dirs', 'data_rl/replay_nohex_pasha',
            '--out-dir', 'checkpoints_rl_nohex',
            '--target-danger', "$danger",
            '--epochs', '35',
            '--batch-size', '1024',
            '--amp', 'bf16',
            '--lr', '3e-4',
            '--weight-decay', '0.02',
            '--tau', '0.70',
            '--gamma', '0.96',
            '--dropout', '0.25',
            '--d-model', '128',
            '--n-layers', '2',
            '--n-heads', '4',
            '--ensemble-size', '5',
            '--patience', '5',
            '--gpu-resident'
        )
        $stageLabels += '阶段1-预训练: 训练无海克斯 6D 5集成底座 -> checkpoints_rl_nohex/rl_agent_best.pt'
        $stageCommands += ,$trainArgs
    }
    default {
        $workers = 8; $timeScale = 6.0; $danger = 6; $rounds = 25; $runsPerRound = 48; $dynaSimRuns = 0
        $normalPrio = $true
        $tempStart = '0.10'; $epsStart = '0.10'
        switch ($choice) {
            '2' {
                $workers = 8; $timeScale = 6.0; $danger = 6; $rounds = 25; $runsPerRound = 48; $dynaSimRuns = 0; $normalPrio = $true
            }
            '3' {
                $workers = 4; $timeScale = 6.0; $danger = 6; $rounds = 10; $runsPerRound = 24; $dynaSimRuns = 0; $normalPrio = $false
            }
            '4' {
                $workers = 8; $timeScale = 6.0; $danger = 8; $rounds = 15; $runsPerRound = 32; $dynaSimRuns = 0; $normalPrio = $true
                $tempStart = '0.10'; $epsStart = '0.10'
            }
            '5' {
                $workers = Read-IntDefault '并发 Worker 数 (1-16)' 8 1 16
                $danger = Read-IntDefault '目标难度 Danger (5-8)' 6 5 8
                $rounds = Read-IntDefault '在线自进化轮数 Rounds' 15 1 100
                $runsPerRound = Read-IntDefault '每轮采集局数 Runs/Round' 48 1 200
                $timeScale = Read-DoubleDefault '物理加速倍率 TimeScale (1-20)' 6.0 1.0 20.0
                $dynaSimRuns = Read-IntDefault '每轮 Dyna 模拟推演局数 (0=关闭)' 200 0 2000
            }
        }
        if ($danger -eq 8) {
            $replayDir = 'data_rl/replay_d8'
            $outDir = 'checkpoints_rl_d8'
            $warmstartTarget = 32
            $logTag = 'stage2_hex_d8'
        } else {
            $replayDir = 'data_rl/replay'
            $outDir = 'checkpoints_rl'
            $warmstartTarget = 48
            $logTag = 'stage2_hex_d6'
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
            '--warmstart-lr-scale', '0.15',
            '--batch-size', '1024',
            '--amp', 'bf16',
            '--ucb-beta', '0.15',
            '--policy-device', 'cuda',
            '--gpu-resident',
            '--train-max-recent-runs', '2800',
            '--auto-dr-recent-runs', '1800',
            '--dyna-sim-runs', "$dynaSimRuns",
            '--dyna-pessimism', '0.25',
            '--dyna-sim-weight', '0.10',
            '--dyna-wm-refresh', '5',
            '--temp-start', $tempStart,
            '--temp-end', '0.02',
            '--eps-start', $epsStart,
            '--eps-end', '0.05',
            '--watchdog-sec', '75'
        )
        if ($normalPrio) {
            $pyArgs += '--normal-prio'
        }
        if ($danger -eq 6) {
            $wmQuarantineDir = Join-Path $MLRoot 'data_rl\replay_reroll_quarantine\episodes'
            if (Test-Path $wmQuarantineDir) {
                $pyArgs += @('--wm-extra-dirs', 'data_rl/replay_reroll_quarantine/episodes')
            }
        }
        $outBest = Join-Path (Join-Path $MLRoot $outDir) 'rl_agent_best.pt'
        if ((-not (Test-Path $outBest)) -and (Test-Path $NoHexBestCkpt)) {
            $pyArgs += @('--init-checkpoint', 'checkpoints_rl_nohex/rl_agent_best.pt')
            Write-Host '[热启动] 检测到阶段1无海克斯底座，将自动作为阶段2初始权重微调（世界模型仍只用海克斯数据）。' -ForegroundColor Green
        }
        $stageLabels += "阶段2: 开海克斯自进化 (workers=$workers, danger=$danger, rounds=$rounds x $runsPerRound, dyna=$dynaSimRuns)"
        $stageCommands += ,$pyArgs
    }
}

Ensure-NoTexPck
$logFile = Join-Path $logDir ("train_{0}_{1}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'), $logTag)

Write-Host ''
for ($i = 0; $i -lt $stageCommands.Count; $i++) {
    Write-Host ("[步骤 {0}/{1}] {2}" -f ($i + 1), $stageCommands.Count, $stageLabels[$i]) -ForegroundColor Green
    Write-Host ("[命令预览] python {0}" -f ($stageCommands[$i] -join ' ')) -ForegroundColor DarkGray
}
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
$exitCode = 0
try {
    $ErrorActionPreference = 'Continue'
    for ($i = 0; $i -lt $stageCommands.Count; $i++) {
        $banner = ("[步骤 {0}/{1}] {2}" -f ($i + 1), $stageCommands.Count, $stageLabels[$i])
        Write-Host ''
        Write-Host $banner -ForegroundColor Cyan
        $logWriter.WriteLine($banner)
        & python @($stageCommands[$i]) 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            $logWriter.WriteLine($line)
        }
        $exitCode = $LASTEXITCODE
        if ($exitCode -ne 0) {
            Write-Host ("[中止] 第 {0} 步退出码非 0: {1}" -f ($i + 1), $exitCode) -ForegroundColor Yellow
            break
        }
    }
    Write-Host ''
    if ($exitCode -eq 0) {
        Write-Host '[完成] 全部步骤已顺利结束！' -ForegroundColor Green
    } else {
        Write-Host ("[结束] 退出码: {0}" -f $exitCode) -ForegroundColor Yellow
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
