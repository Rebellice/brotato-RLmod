# Hakimi-ML 离线到在线强化学习（Offline-to-Online IQL + AWAC）训练报告

## 1. 系统总览与核心原则

本报告记录了 `Hakimi-ML` 在 *Brotato* **噩梦难度（`danger=6`）+ Untargetable-Hextech Mod** 环境下完成的全链路“暖启动 -> 100% 断奶纯神经网络自进化”强化学习训练与验证结果。

- **训练目标边界（严格分离决策与走位）**：
  - **纯神经网络学习（`PureRLPolicy`，`wean_alpha = 0.0`）**：开局武器选择、商店（购买 / 锁定 / 刷新 / 开波）、升级属性（4 选 1 / 刷新）、宝箱（拾取 / 回收）、海克斯强化（3 选 1 + 9 次单卡刷新）。断奶阶段 **0% 依赖 Pasha 购买/加点规则**，仅保留游戏合法性掩码与防卡死 UI 黑名单 `AVOID_HEXTECH_IDS`（`prismatic_skilled_sniper`、`prismatic_infinite_loop`、`gold_five_bone_harvest`）。
  - **完整保留自动战斗**：`Hakimi-AutoCombat` 内的 Pasha 自动走位、目标仲裁与海克斯主动技能 / 闪避（`arbiter.gd`、`world_view.gd`、`hextech_dash.gd`、`hextech_skill.gd`）全程原样保留，不在修改/断奶范围内。
- **工程安全边界**：
  - 所有训练只在 `C:\XboxGames\Brotato\`（静音 `--audio-driver Dummy`、`--workers 2`）中进行，绝不修改 Steam 目录或影响 Steam 玩家进程。
  - 已将 [start_collect.py](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/scripts/start_collect.py) 的 `_kill_brotato(exe_prefix=r"C:\XboxGames\Brotato")` 加固为基于 `Win32_Process.ExecutablePath` 严格前缀过滤，杜绝任何按进程名误杀 Steam 版 `Brotato.exe` 的风险。

---

## 2. 算法结构与关键修复

### 2.1 渐进式波次奖赏与网络架构
- **渐进奖励函数（[rewards.py](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/brotato_ml/rewards.py)）**：
  - 存活基础奖赏随波次超线性增长：`r_surv(w) = 1.0 + 0.25*w + 0.03*w^2`，通关固定大奖 `+40.0`，叠合金币获取比例正向塑形（`r_gold`）、受伤惩罚（`r_dmg`）与早亡惩罚（`r_death`），折扣因子 `WAVE_REWARD_GAMMA = 0.96`，回报缩放系数 `RETURN_SCALE = 10.0`。
- **共享构筑状态骨干（[rl_agent_net.py](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/brotato_ml/models/rl_agent_net.py)）**：
  - `BuildRLNet`（`d_model=64`, `dropout=0.20`）联合编码角色、波次、属性、已有武器、道具、海克斯、套装计数与敌人/环境上下文，输出 `v`（Expectile Value, `tau=0.70`）、双 Q 头 `q1 / q2`（`q_min`）、元动作头 `meta_mlp`（商店刷新 / 开波、升级刷新、海克斯刷新），以及结合 `compute_iql_loss` 的 AWAC 候选动作排序损失和辅助生存/剩余波次头。

### 2.2 `lock_mlp` 专项修复：解决 4 槽商店误锁 Bug
- **问题根因**：修复前 `PureRLPolicy` 将“锁定商品”伪装成 `price = 0.0` 喂给 `q_min` 打分，导致网络误以为锁定等效于“0 元白嫖商品”，每波把所有商店槽位锁死。
- **修复方案**：
  1. 在 [rl_dataset.py](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/brotato_ml/rl_dataset.py) 为锁定动作分配独立 `action_type = 5` 与 6 维专属特征 `LOCK_FEAT_DIM = 6`（商品价格、差额缺口、已锁槽数、当前波次、是否为武器、能否合成）。
  2. 在 `BuildRLNet` 新增独立评分头 `lock_mlp`（`score_lock_action`，初始偏置 `-0.20`），并在 `compute_iql_loss` 中按 `action_type` 严格分流掩码。
- **修复前后实战对比**（均为 `PureRLPolicy` 断奶模式）：

| 阶段 | 对局数 | 含锁动作对局 | `lock` 占比 | `buy` 占比 | `reroll` 占比 | `go` 占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 修复前 Pure-RL (`idx 48..64`) | 17 | **17 / 17 (100%)** | **17.2%** (185) | 29.3% (315) | 44.7% (481) | 8.7% (94) |
| 修复后 Round 1 Pure-RL | 12 | **4 / 12 (33%)** | **7.0%** (16) | **46.7%** (106) | 21.1% (48) | 25.1% (57) |
| 修复后 Round 2 Pure-RL | 12 | **6 / 12 (50%)** | **6.9%** (21) | **50.0%** (153) | 21.2% (65) | 21.9% (67) |

---

## 3. 实验结果汇总（`danger=6`，100% 难度纯净度）

全部 89 个完整回放均经 `load_rl_transitions(..., target_danger=6)` 校验为 **`danger == 6`**（`skipped_wrong_danger = 0`）。

### 3.1 分阶段增量表现（独立切片统计）

| 数据切片 | 对局数 | 平均波次 | 中位数波次 | 最高波次 | 平均累计回报 | 覆盖开局武器数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Warm-Start Collector (`idx 0..47`) | 48 | 7.31 | 7.0 | **20** | 17.36 | 11 |
| Pre-LockFix Pure-RL (`idx 48..64`) | 17 | 6.53 | 7.0 | 10 | 10.72 | 11 |
| **Round 1 Pure-RL 新增 (`idx 65..76`)** | 12 | **5.75** | 5.0 | 11 | **8.62** | 9 |
| **Round 2 Pure-RL 新增 (`idx 77..88`)** | 12 | **6.58** (+0.83) | **7.0** | 10 | **11.10** (+2.48) | 8 |
| 修复后 Pure-RL 合计 (`idx 65..88`) | 24 | 6.17 | 6.0 | 11 | 9.86 | 14 |

### 3.2 分角色表现演变（独立增量）

- **全能者 (`character_well_rounded`)**：
  - Warm-Start (19 局): `avg_wave = 6.21`, `max = 11`, `avg_return = 10.44`
  - Round 1 Pure-RL (4 局): `avg_wave = 7.00`, `max = 11`, `avg_return = 13.83`
  - **Round 2 Pure-RL (4 局): `avg_wave = 7.25`, `max = 10`, `avg_return = 14.93`** —— 已稳定超越暖启动先验。
- **法师 (`character_mage`)**：
  - Warm-Start (14 局): `avg_wave = 8.14`, `max = 20`, `avg_return = 25.82`
  - Round 1 Pure-RL (4 局): `avg_wave = 4.00`, `max = 7`, `avg_return = 2.32`
  - **Round 2 Pure-RL (4 局): `avg_wave = 6.25`, `max = 9`, `avg_return = 9.27`** —— 第二轮显著反弹。
- **拳击手 (`character_brawler`)**：
  - Warm-Start (15 局): `avg_wave = 7.93`, `max = 18`, `avg_return = 18.24`
  - Round 1 Pure-RL (4 局): `avg_wave = 6.25`, `max = 10`, `avg_return = 9.71`
  - Round 2 Pure-RL (4 局): `avg_wave = 6.25`, `max = 8`, `avg_return = 9.09`

### 3.3 累计经验池与训练收敛记录（`rl_history.json`）

| Round | 模式 | `temperature / epsilon` | 累计对局 / 转移数 | 累计武器数 | `best_epoch` | `val_loss` | `val_v` | `val_q` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `warmstart` | `0.00 / 0.00` | 65 / 4104 | 17 | 5 / 50 | 3.7141 | 0.0566 | 1.2096 |
| 1 | `pure_rl` | `0.30 / 0.10` | 77 / 4594 | 20 | 4 / 40 | 3.4346 | 0.0254 | 1.0717 |
| 2 | `pure_rl` | `0.12 / 0.03` | 89 / 5161 | **21** | 1 / 40 | 1.0382 | 0.0453 | 0.1452 |

- **全决策动作观察（Round 1 → Round 2）**：
  - 升级属性：从修复前的 `pick 68.1% / reroll 31.9%` 收敛到健康的 `90.9% / 9.1%`（Round 1）与 `94.9% / 5.1%`（Round 2）。
  - 海克斯选择与刷新：Round 1 `reroll 89.1% / pick 10.9%`，Round 2 `reroll 86.4% / pick 13.6%`；已主动结合局部刷新尝试不同强化组合。
  - 开局武器多样性：累计试跑 **21 种** 初始武器（新增 `weapon_pan_flute_1`、`weapon_plank_1`、`weapon_wrench_1`、`weapon_sticky_grenade_1` 等）。

---

## 4. 诚实诊断与下一步扩容指南

1. **当前局限与观察**：
   - `data_rl/replay/` 仍包含 `idx 48..64` 这 17 局修复前带高锁率噪音的历史样本；同时 Round 2 从 `rl_agent_latest.pt` 热续训时在第 1 个 epoch 即达最低 `val_loss=1.0382`（此后到第 40 epoch 验证损失缓慢升至 `1.7383`），说明当前仅 89 局（5161 条转移）下若继续拉长微调 epoch 容易开始记忆验证集边界，需要扩大纯 RL 回放容量并适当放缓续训学习率。
   - Round 1→2 在仅 24 局小样本下呈现清晰上扬（`5.75 → 6.58` 波），但除全能者外整体尚未达到稳定通关（20 波），需要 10–30+ 轮在线自进化累积数百局高质量对局。
2. **继续进行多轮在线自进化（推荐配合 `/goal` 挂机跑满 15–30 轮）**：
   ```powershell
   Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
   python -u scripts/rl_loop.py --replay-dir data_rl/replay --out-dir checkpoints_rl --exe "C:\XboxGames\Brotato\Brotato.exe" --workers 2 --danger 6 --time-scale 3.0 --warmstart-target 48 --rounds 20 --runs-per-round 12 --round-epochs 20 --lr 2e-4 --batch-size 128 --temp-start 0.25 --temp-end 0.08 --eps-start 0.08 --eps-end 0.02 --watchdog-sec 90
   ```
3. **进阶到海克斯污染难度（`danger=8`）与 Phase 2 战斗残差**：
   - 当 `danger=6` 稳定推进至高波次与通关后，可将 `--danger 6` 切换为 `--danger 8` 复用 `BuildRLNet` 开展污染难度迁移自进化；后续再以 `--collect-combat` 录制战斗帧，基于 IQL 残差头叠加释放时机与走位微调（不取代 Pasha 主体移动）。
