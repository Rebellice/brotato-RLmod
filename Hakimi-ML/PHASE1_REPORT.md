# Hakimi-ML Phase 1 Report (Nightmare / Danger 6)

> 本报告记录了 **Phase 1（构筑 + 商店 + 升级 + 宝箱 + 海克斯9选刷联合决策网络 `JointBuildValueNet`）** 在 **噩梦难度（`danger = 6`）** 下的完整闭环数据采集、ROCm GPU 训练与双开静音实测结果。

---

## 1. 工程环境与基础设施验收

- **工程版隔离工作目录**：`C:\XboxGames\Brotato\mods-src\`（仅追踪 `Hakimi-AutoCombat/`、`Hakimi-ML/`、`build_mod.py` 与 `.gitignore`；XboxGames 游戏本体文件与 `Untargetable-Hextech.zip` 未作任何改动）。
- **Steam 版彻底还原**：Steam 目录已恢复至项目启动前 37 文件原版并重新打包，临时 `Hakimi-ML` 已从 Steam 清除。
- **物理同步倍速与静音**：双开 `C:\XboxGames\Brotato\Brotato.exe`（`--audio-driver Dummy`、`3.0x` 波内加速、`iterations_per_second = 180`），实测稳定保持 `phys_fps = 60.0` 且战败后原地自动重开（自动处理 `Retry_WaveContainer`、`MenuEndRun`、`EndRun -> NewRunButton`）。
- **海克斯专项修复**：
  - 黑名单严格避让 `AVOID_HEXTECH_IDS = {"prismatic_skilled_sniper", "prismatic_infinite_loop", "gold_five_bone_harvest"}`，并在采样前过滤、主动重随。实测 24 局基线 + 12 局评估**误选 0 次**。
  - 修复 [hextech_skill.gd](file:///C:/XboxGames/Brotato/mods-src/Hakimi-AutoCombat/steering/hextech_skill.gd) 覆盖全部 20 个 R 键主动海克斯的就绪接口（`can_trigger` / `can_recall`（倒钩）/ `can_throw`（史上最大雪球）/ `can_trigger_burst`（炼狱扳机）+ `hud_state()["prompt"]` 兜底）。
  - 尊重作者 `DASH_BY_DEFAULT = false` 设定，在 [hextech_dash.gd](file:///C:/XboxGames/Brotato/mods-src/Hakimi-AutoCombat/steering/hextech_dash.gd) 增加 `HextechService.has_dash(pi)` 检测与触发阈值微调；实测在选到闪避海克斯的局中成功触发 **116 次** `BOTLOG HEXTECH_DASH`。
- **单元测试**：`python -m unittest discover -s tests -v` **21/21 全部通过**。
- **运行态清理**：已确认无 `Brotato.exe` 残留进程，`runtime_config.json` 中 `"enabled": false`，`%APPDATA%\Brotato\hakimi_ml.json` 已删除。

---

## 2. RX 9070 XT (ROCm GPU) 训练摘要

- **数据集**：24 局完整噩梦（`danger=6`）基线对局 -> **779 train / 213 val** 转移样本（按 `run_id` 严格切分 20/4 局）。
- **训练命令**：
  ```powershell
  Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
  python -u scripts/train_joint_value.py --episodes-dir data/episodes --out-dir checkpoints --epochs 60 --batch-size 128 --lr 3e-4
  ```
- **训练耗时**：**17 秒**（ROCm `cuda` 设备），全程有限数值无 NaN/Inf。
- **收敛表现**（详见 [train_summary.json](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/checkpoints/train_summary.json)）：
  - `best_epoch = 1`：`val_loss = 2.4345`，`next_survive_acc = 0.746`，`dmg_mae = 12.84`，`gold_mae = 107.53`，`rem_waves_mae = 2.29`。
  - 至 Epoch 60：`train_loss` 降至 `0.0662`，但 `val_loss` 升至 `7.2961`（表明 24 局样本规模下模型迅速记住训练集、出现早熟过拟合）。

---

## 3. 噩梦难度（`danger = 6`）A/B 实测对比

| 指标 | 基线先验策略 (`data/episodes`) | Phase 1 神经网络 (`data_eval_p1`) |
| --- | ---: | ---: |
| 完整局数 | 24 | 12 |
| 通关局数 / 胜率 | 0 / 24 (0.0%) | 0 / 12 (0.0%) |
| 平均最终波次 (`avg_wave`) | **5.92** | 5.33 |
| 中位 / 最高波次 | **6.0 / 10** | 5.0 / 7 |
| 场均单波金币 (`avg_gold/wave`) | **82.2** | 49.4 |
| 场均单波受伤 (`avg_dmg/wave`) | **11.4** | 13.9 |
| 海克斯决策次数 / 重随率 | 127 / 70.9% | 62 / 72.6% |
| 禁用海克斯误选数 (`AVOID_HEXTECH_IDS`) | **0** | **0** |
| 商店 `buy / reroll / lock` 分布 | 323 / 101 / 29 | 113 / 111 / 2 |
| 升级选择次数（平均每波） | 143（1.01 次/波） | 182（2.84 次/波） |

### 分角色明细

| 角色 | 基线局数 / 均波（最高） | 神经评估局数 / 均波（最高） |
| --- | --- | --- |
| 全能者 (`character_well_rounded`) | 8 局 / 6.25（10） | 5 局 / 5.40（6） |
| 斗士 (`character_brawler`) | 9 局 / 6.67（8） | 4 局 / 6.50（7） |
| 法师 (`character_mage`) | 7 局 / 4.57（6） | 3 局 / 3.67（5） |

---

## 4. 关键诊断结论

1. **为什么第一轮神经网络比先验基线略低（5.33 vs 5.92 波）？**
   - **过度刷新导致前期贫穷**：基线组每波平均商店购买 `2.27` 次、刷新 `0.71` 次，升级仅 `1.01` 次/波；而神经策略在 `epoch=1` 早停权重下，商店几乎买 1 次就刷新 1 次（`113 buy / 111 reroll`）、升级刷到 `2.84` 次/波，把前期宝贵的经济全浪费在无效重随上（`avg_gold/wave` 从 `82.2` 暴跌到 `49.4`），战力跟不上第 5–7 波怪物膨胀。
   - **数据量与胜率稀疏**：24 局全败意味着 `win_logit` 头几乎没有正例梯度；仅 20 局训练集的规模让 128 维 Transformer 仅 1 个 epoch 后就开始过拟合验证集。
2. **正面验证成果**：
   - 全链路并发、原地重开、9 次海克斯单卡精准重随、黑名单安全避让、全 20 个 R 键技能与 5 个海克斯闪避触发全部在实战中稳定工作。

---

## 5. Phase 1 迭代 2：融合 Pasha 购物 / 升级 / 武器先验后的 A/B 实测对比

针对第 4 节诊断的“过度重随烧光前期经济 + 法师错拿远程初始武器”问题，在不重新训练（**完全复用同一份 `checkpoints/joint_value_best.pt`**、`--prior-blend 0.25`）的前提下，将 Pasha 的 `ShopAdvisor` 评分、经济门槛（`min_buy` / `reroll_keep` / `max_rerolls` / `LOCK_MIN_SCORE=28` / `LOCK_REACH=70`）及分角色武器偏好（`CHAR_WEAPON_PREFS`）正式融入模组传参与 `NeuralAfterstatePolicy` / `CollectorPolicy`，在噩梦难度（`danger=6`）重新进行 12 局静音实测（`data_eval_p1_pasha`）：

### 三方实测总览

| 指标 | 基线 (`data/episodes`, 24 局) | 融合前神经 (`data_eval_p1`, 12 局) | **融合 Pasha 神经 (`data_eval_p1_pasha`, 12 局)** |
| --- | ---: | ---: | ---: |
| 完整局数 / 总波数 | 24 / 142 | 12 / 64 | **12 / 93** |
| 通关局数 | 0 / 24 | 0 / 12 | 0 / 12 |
| **平均波次 (`avg_wave`)** | 5.92 | 5.33 | **7.75（较融合前 +45.4%，较基线 +30.9%）** |
| **中位 / 最高波次** | 6.0 / 10 | 5.0 / 7 | **8.5 / 15** |
| **场均单波金币 (`avg_gold/wave`)** | 82.2 | 49.4 | **140.4（+184%）** |
| 场均单波受伤 (`avg_dmg/wave`) | 11.4 | 13.9 | 14.0 |
| 商店 `buy / lock / reroll`（`reroll/buy`） | 323 / 29 / 101（`0.31`） | 113 / 2 / 111（`0.98`） | **267 / 11 / 171（`0.64`）** |
| **升级重随次数 / 每波重随率** | 0 / `0.00` | 121 / `1.89` | **1 / `0.01`** |
| 海克斯决策 / 重随率 / 禁用误选 | 127 / 70.9% / `0` | 62 / 72.6% / `0` | 54 / 63.0% / **`0`** |

### 分角色对比明细（均波 / 最高波次）

| 角色 | 基线 (24 局) | 融合前神经 (12 局) | **融合 Pasha 神经 (12 局)** | 初始武器变化 |
| --- | --- | --- | --- | --- |
| 全能者 (`well_rounded`) | 6.25（10） | 5.40（6） | 4.83（9，含 3 局 w3-w4 早死） | `weapon_smg_1` |
| 斗士 (`brawler`) | 6.67（8） | 6.50（7） | **10.67（15，单局 2855 金币）** | `weapon_fist_1` |
| 法师 (`mage`) | 4.57（6） | 3.67（5） | **10.67（12，提升 +191%）** | `weapon_smg_1` → **`weapon_taser_1`** |

**关键结论**：
1. 融合 Pasha 购物与升级先验直接把过度烧钱刷新压了下来，同一权重下全角色平均波次提升 **+45.4%**（最高达 **15 波**），**斗士**和拿对 `weapon_taser_1` 的**法师**双双突破 **`10.67` 均波**；
2. 建议基于 `data_eval_p1_pasha` 风格继续用 `--mode neural_collect --prior-blend 0.35` 扩采 40–60 局高质量中后期数据重训模型，再稳步升阶到海克斯污染（`--danger 8`）与 Phase 2 战斗 RL。

---

## 6. 下一步可执行指令

### 6.1 扩采高质量噩梦数据或升阶海克斯污染（`--danger 8`）
```powershell
Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
python -u scripts/start_collect.py --mode neural_collect --checkpoint checkpoints/joint_value_best.pt --prior-blend 0.35 --exe "C:\XboxGames\Brotato\Brotato.exe" --workers 2 --danger 6 --time-scale 3.0 --max-runs 30 --epsilon 0.15 --watchdog-sec 90
```
```powershell
Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
python -u scripts/start_collect.py --mode neural_collect --checkpoint checkpoints/joint_value_best.pt --prior-blend 0.35 --exe "C:\XboxGames\Brotato\Brotato.exe" --workers 2 --danger 8 --time-scale 3.0 --max-runs 24 --epsilon 0.15 --watchdog-sec 90
```

### 6.2 进入 Phase 2：战斗残差强化学习（Residual IQL）
- 设计要点见 [DESIGN.md](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/DESIGN.md)：在启用 `collect_combat` 帧采样后，用离线 IQL 同步学习：
  1. 走位残差角度/停顿控制（弥补高波次与前期脆皮弹幕躲避）；
  2. 空格主动闪避（Space Dash）触发时机；
  3. **R 键海克斯主动技释放时机**（替代当前 [hextech_skill.gd](file:///C:/XboxGames/Brotato/mods-src/Hakimi-AutoCombat/steering/hextech_skill.gd) 中的固定启发式阈值）。
