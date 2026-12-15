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

## 5. 下一步可执行指令

### 5.1 提升 Phase 1 决策质量的推荐迭代
1. **用神经+先验混合采集扩展训练集至 60–100 局**（先降低 Shop/Upgrade 过度刷新倾向或提高 `prior_blend` 至 `0.50` 后采集更多中后期高波次数据）：
   ```powershell
   Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
   python -u scripts/start_collect.py --mode neural_collect --checkpoint checkpoints/joint_value_best.pt --prior-blend 0.50 --exe "C:\XboxGames\Brotato\Brotato.exe" --workers 2 --danger 6 --time-scale 3.0 --max-runs 30 --epsilon 0.15 --watchdog-sec 90
   ```
2. **升阶到海克斯污染难度（`--danger 8`）采集与评测**：
   ```powershell
   Set-Location 'C:\XboxGames\Brotato\mods-src\Hakimi-ML'
   python -u scripts/start_collect.py --mode collect --exe "C:\XboxGames\Brotato\Brotato.exe" --workers 2 --danger 8 --time-scale 3.0 --max-runs 24 --epsilon 0.20 --temperature 1.0 --watchdog-sec 90
   ```

### 5.2 进入 Phase 2：战斗残差强化学习（Residual IQL）
- 设计要点见 [DESIGN.md](file:///C:/XboxGames/Brotato/mods-src/Hakimi-ML/DESIGN.md)：在启用 `collect_combat` 帧采样后，用离线 IQL 同步学习：
  1. 走位残差角度/停顿控制（弥补高波次弹幕与冲锋怪躲避）；
  2. 空格主动闪避（Space Dash）触发时机；
  3. **R 键海克斯主动技释放时机**（替代当前 `hextech_skill.gd` 中的固定启发式阈值）。
