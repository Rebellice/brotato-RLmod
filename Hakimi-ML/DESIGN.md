# Hakimi-ML: Full-Pipeline ML/RL Architecture for Brotato + Untargetable-Hextech

## 1. Core Design Philosophy

1. **Decoupled Two-Brain + Strongly-Coupled Build State**:
   - **Brain 1 (Combat Brain — 15–20 Hz micro-control)**: Handles movement heading (24 compass candidates + stand-still) and Hextech active dash timing/direction. Never directly handles long-horizon economy.
   - **Brain 2 (Joint Build + Shop + Hextech Brain — Event-driven)**: Unifies **Character Traits**, **Held Weapons & Sets**, **Held Items**, **Held Hextech Augments**, **Gold**, **Wave**, and **Upcoming Wave Profile** into a single strongly-coupled **Afterstate Build-Value Network** $V_\psi(B, G, W, \text{NextWave}, C)$.
   - Why unified? Hextech augments, characters, weapons, and items form tight non-linear synergies (and exclusions): e.g., an augment scaling with `stat_armor` or `stat_curse` changes optimal shop stat weights immediately, while current weapons/sets determine which new Hextech augment is transformative vs. dead weight.

2. **Preserve Pasha/Hakimi Geometric & Rule Priors**:
   - `steering/world_view.gd` already extracts exact threat trajectories, pillar arm/disarm clocks, blade line segments, spawn markers, and 63-character mechanics.
   - `steering/arbiter.gd` already computes 22 decomposed HP-unit cost/opportunity features for all 25 movement candidates.
   - Instead of re-learning 2D collision physics from pixels/coordinates, the Combat Brain uses a **Zero-Init Residual Candidate-Attention Scorer** on top of `-ArbiterCost`, guaranteeing baseline competence from Step 0.

---

## 2. Brain 2: Joint Build + Hextech + Shop Architecture

### 2.1 Unified State Representation ($s_{\text{build}}$)
1. **Character & Wave Context**:
   - `character_id` embedding + 10D mechanics vector (no-heal, HP-shop, gold-to-HP, armor/dodge scaling, ranged/melee lock, etc.)
   - `wave` (1..20 normalized), `danger` (0..5), `next_wave_flags` (elite, horde, boss), `last_wave_dmg`, `last_wave_gold`
2. **Stats & Derived Multipliers (35D)**:
   - Core Brotato stats (`max_hp`, `hp_regen`, `lifesteal`, `damage`, `melee_damage`, `ranged_damage`, `elemental_damage`, `attack_speed`, `crit_chance`, `engineering`, `range`, `armor`, `dodge`, `speed`, `luck`, `harvesting`, `curse`, `pickup_range`, etc.)
   - Explicit derived non-linear quantities: effective HP (`max_hp / (1 - armor_reduction) / (1 - dodge)`), estimated weapon DPS given `scaling_stats`, economy saturation signals.
3. **Weapon Set Encoder (DeepSets + Set Synergy Counts)**:
   - Held weapons (up to 6+ slots): `[type, tier, base_dps, scaling_weights, copy_count_for_combine, set_multi_hot]` -> element-wise MLP + sum/max pooling + explicit set tier counts (`set_precise`, `set_elemental`, `set_blunt`, `set_gun`, `set_tool`, etc.).
4. **Special Item Tags**:
   - Compact vector tracking held counts and key non-stat item flags (pierce, bounce, turret, landmine, tree, garden, piggy_bank, explosion_size, etc.).
5. **Hextech Augment Set Encoder (183 Augments)**:
   - Each held augment $a_k$ is encoded by:
     - `augment_id` learned embedding (vocab size = 184 incl. PAD/UNK)
     - Static 30D catalog prior vector extracted from `Untargetable-Hextech` `augment.json` (tier, `capabilities`, parsed `{scaling:stat_xxx:factor}`, semantic mechanic tags: dash, shield, turret, explosion, burn, economy, reroll, on-hit, kill-stack, curse, hp-cost, tree).
   - Passed through a 2-layer **Set Self-Attention** block (no positional encoding) so augment-to-augment interactions are captured.
6. **Cross-Attention Fusion**:
   - Queries from `[Character + Stats + WeaponSummary]` attend over `[Held Hextech Augment Tokens]` and `[Held Weapon Tokens]`, outputting a unified build representation $z_B$.

### 2.2 Multi-Task Value Heads
From $z_B$, `JointBuildValueNet` predicts:
1. `win_logit`: $\text{logit}\,P(\text{Win}_{20})$
2. `rem_waves`: $\mathbb{E}[\text{RemainingWavesSurvived}]$
3. `next_survive_logit`: $\text{logit}\,P(\text{Survive}_{w+1})$
4. `next_dmg`: $\mathbb{E}[\text{DamageTaken}_{w+1}]$
5. `next_gold`: $\mathbb{E}[\text{GoldEarned}_{w+1}]$

Composite decision score:
$$V_\psi(s) = w_1 \sigma(\text{win\_logit}) + w_2 \frac{\text{rem\_waves}}{20} + w_3 \sigma(\text{next\_survive\_logit}) - w_4 \frac{\text{next\_dmg}}{\text{EHP}} + w_5 \log(1 + \text{next\_gold})$$

### 2.3 Unified Afterstate Decision Rules
- **Hextech Selection (3 cards + single-card rerolls)**:
  - For each candidate card $i \in \{0,1,2\}$, simulate hypothetical post-pick state $s'_i = \text{ApplyHextech}(s, a_i)$ and score $V_\psi(s'_i)$.
  - When `rerolls_left > 0`, compare $\max_i V_\psi(s'_i)$ against expected reroll value (baseline: threshold / learned reroll-advantage head) to decide `pick(i)` vs `reroll(worst_slot)`.
- **Level-Up (4 options + reroll)** & **Crate (take vs recycle)**:
  - Apply deterministic stat/item transition $s'_i$ and evaluate $V_\psi(s'_i)$.
- **Shop (buy / lock / reroll / go)**:
  - Buy: $\Delta V = V_\psi(\text{ApplyBuy}(s, x_i)) - V_\psi(s)$ (handles 3-of-a-kind weapon combines).
  - Lock: discounted next-wave expected gain minus shelf-slot opportunity cost.
  - Reroll: compare learned reroll-value / Monte-Carlo expected shop value minus `reroll_price` against `go` baseline.

### 2.4 Dyna Surrogate Acceleration (Phase 1 -> Phase 3)
- Heads 3–5 (`next_survive`, `next_dmg`, `next_gold`) form a learned combat-wave surrogate, enabling fast Python-side virtual 20-wave shop + Hextech rollouts without waiting on the Godot client.

---

## 3. Brain 1: Combat Brain (Phase 2)

- **Input**:
  - Candidate feature tensor $\Phi(s) \in \mathbb{R}^{25 \times 22}$ (24 compass angles + stand-still, each with decomposed Arbiter cost/reward components).
  - Global context $g(s) \in \mathbb{R}^{32}$ (HP ratio, EHP, lifesteal, speed, weapon range, DPS, wave clock, boss/elite active, 10D character mechanics vector, Hextech combat flags such as dash cooldown/charges/shield).
- **Network**:
  - Per-candidate MLP -> Circular 1D Conv (kernel=5 across the 24 angles, separate branch for stand-still) -> 4-head Self-Attention -> Zero-Init residual head:
    $$Q_\theta(s, d_i) = -\text{ArbiterCost}(s, d_i) + \alpha \cdot \Delta_\theta(s, d_i)$$
- **Training**: Offline IQL (Expectile $\tau=0.7$, $\beta=3.0$) over multi-policy exploration trajectories + human demonstrations, followed by Online AWAC fine-tuning.

---

## 4. Single-Window High-Speed Steam Sampling & Dual Deployment

1. **Single-Window Steam Constraint**:
   - Respects Steam ownership and runs inside one single Brotato client window.
   - Maximizes throughput via **Physics-Synced Speedup**:
     - Sets `Engine.time_scale` (target benchmarked across `2.0`, `4.0`, `6.0`, `8.0`) and `OS.vsync_enabled = false` while active.
     - Replaces wall-clock `OS.get_ticks_msec()` in AI cooldown/commitment timers with simulated ticks accumulated from `_physics_process(delta)`.
     - Monitors `effective_speedup = sim_sec / wall_sec` and `phys_fps = phys_ticks / sim_sec` (target ~60 Hz; drops indicate physics-step ceiling).
   - Seamless auto-loop (`--ml-autoloop=1` or runtime config) auto-selects benchmark characters (`character_well_rounded`, `character_brawler`, `character_mage` on Danger 5) and restarts after win/loss.
2. **Dual Deployment**:
   - **Training/Collection**: Godot <-> Python local TCP NDJSON (`127.0.0.1:18765`) with ROCm PyTorch (`AMD Radeon RX 9070 XT`).
   - **Release**: Export lightweight quantized/float weights JSON into `Hakimi-AutoCombat` and execute forward pass natively in pure GDScript with zero Python dependency.
