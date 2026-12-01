# UNISON: architecture

The formulas and settings behind the code in `unison/`. Values match `configs/base.yaml` and `configs/frozen_params.json`.

UNISON (UNcertainty-aware Information Sharing for Online Navigation): per robot, a Bayesian RBF map built online from its own and its neighbours' raw LiDAR scans gives h = −(μ + βσ); h enters a CBF-CLF-QP; a sub-goal layer handles deadlocks. No offline training. It replaces OE-CLBF's SVM + GAT map and its random exploration; dynamics, sensor, QP and evaluation are shared.

## Notation

| Symbol | Meaning | Value |
|---|---|---|
| p_i, u_i | position and velocity command of robot i; ṗ = u | — |
| Δt | control step | 0.1 s |
| r | robot radius | 0.1 m |
| v_max | speed limit | 0.5 m/s |
| R_c | communication radius; neighbours N_i = {j ≠ i : ‖p_i − p_j‖ ≤ R_c} | 2.5 m |
| L, d_max | LiDAR beams, range; beam l has direction e_l = (cos a_l, sin a_l), a_l = 2πl/L, range d_l | 50, 1.5 m |
| c_k, K | RBF centres on a square lattice of spacing s over [−0.4, 8.4] × [−0.4, 6.4] | s = 0.2 m, K = 45 × 35 = 1575 |
| ℓ | RBF length scale; bumps cut to 0 beyond 3ℓ | 0.2 m |
| σ_p², σ_n² | prior variance of weights, label-noise variance | 1, 0.3 |
| τ, λ | memory time; forgetting factor λ = e^(−Δt/τ) | 1 s, 0.905 |
| β | uncertainty multiplier in h | 2 |
| m | labelling margin | 0.10 m |
| w_win | half-width of the local solve window | 2.0 m |
| ρ, n_θ, N_s | sub-goal ring radii, directions per ring, re-plan period | {0.4, 0.8} m, 24, 5 steps |
| h_sg | sub-goal feasibility margin (units of h) | 0.05 |
| r_rev, w_rev, H | revisit radius, revisit weight, history (last 120 steps, every 5th) | 0.3 m, 0.6, ≤ 24 points |
| k, k_a, ε, ξ, δ_a | obstacle CBF gain, robot CBF gain, CLF rate, slack weight, robot-pair margin | 1, 1, 10, 1, 0.05 m |

## At a glance

Per robot, per step. Only raw labelled scans and positions travel between robots.

**Per-step algorithm** (all robots synchronously, step t):

1. Every robot i scans (d_l, l = 1..L) and labels its scan: S_i = {(z_n, y_n)} (Labelling).
2. Each active robot i:
   1. forgets: Λ_i ← λΛ_i + (1 − λ)σ_p⁻²I, η_i ← λη_i;
   2. ingests S_j for every j ∈ {i} ∪ N_i, once each: Λ_i += σ_n⁻² Σ ψψᵀ, η_i += σ_n⁻² Σ ψy;
   3. solves the window around p_i: m_w = Λ_w⁻¹η_w (Cholesky);
   4. computes h(p_i), ∇h(p_i);
   5. if t mod N_s = 0: sub-goal q_i ← SUBGOAL(p_i, g_i, history);
   6. u_i ← QP(p_i, q_i, h, ∇h, {p_j : j ∈ N_i}); u_i = 0 if infeasible.
3. p_i ← p_i + u_iΔt. Collision if dist(p_i, obstacles) < r or ‖p_i − p_j‖ < 2r (robot stops, marked failed); success if ‖p_i − g_i‖ ≤ 0.1 m. Episode ends when all robots finish or at t = 1000.

## UNISON vs OE-CLBF

Replaced: the safety map (rows 1-4) and the deadlock escape (row 5). Everything else is identical code.

| Component | OE-CLBF | UNISON | Why |
|---|---|---|---|
| Labels from a scan | Beam end points only: hit or no hit, plus one free point before each hit | Points all along each beam, with an explicit empty gap in front of every surface | End points alone leave the space between robot and wall unlabelled; the gap sets the safety distance on purpose |
| Map | A new SVM trained from scratch every step on the current scans | One Bayesian map per robot, updated every step, with memory that fades over about a second | Keeps what was seen a moment ago, and gives an uncertainty value at every point |
| Unseen or sparse space | Whatever side of the SVM boundary it happens to fall on, often "safe" | Unsafe until data say otherwise (the uncertainty term) | This is where most of OE-CLBF's false-safe errors come from |
| Whose data a robot uses | Neighbours picked by a trained graph-attention network (GAT) | Every neighbour in range, each scan added once | Without attention there is no offline phase, no expert data and no training |
| Getting out of dead ends | Random exploration targets when stuck or infeasible | Sub-goal layer: picks a safe nearby point, avoiding places just visited | Deterministic, and only goes where the map says is safe |
| Controller | CBF-CLF-QP with robot-robot constraints | **Same** | Kept so the comparison is fair |
| Robots, LiDAR, world, metrics | Single-integrator robots, 50-beam 1.5 m LiDAR, 8 robots, same 150 episodes | **Same** | Kept so the comparison is fair |

## Labelling: from a scan to training points

Configuration space: obstacles are grown by r, so the map is a function of the robot centre. For a scan from p, beam l with range d_l (hit if d_l < d_max), points are z = p + s·e_l at spacing ds = ℓ/2 = 0.1 m, all weights 1:

$$
\begin{aligned}
&\text{obstacle } (y=+1): && s \in \{\, d_l - r,\; d_l - r + ds,\; \dots,\; d_l + r \,\} && \text{(hit beams)}\\
&\text{free } (y=-1): && s \in \{\, ds,\; 2ds,\; \dots \,\} \cap [\,0,\; d_l - r - 2m\,] && \text{(hit beams)}\\
& && s \in \{\, ds,\; 2ds,\; \dots \,\} \cap [\,0,\; d_{\max}\,] && \text{(no-hit beams)}\\
&\text{filter:} && \text{drop free } z \text{ if } \min_{\text{hits } h'} \lVert z - h' \rVert \le r + 2m\\
&\text{unlabelled gap:} && s \in (\, d_l - r - 2m,\; d_l - r \,), \quad \text{midpoint } s^\star = d_l - r - m
\end{aligned}
$$

```
robot -- free (-1) --|------ gap 2m ------|=== obstacle (+1) ===|
                d-r-2m      d-r-m        d-r         d         d+r
                         (target μ = 0)  (contact)   (surface)
```

- The fitted mean μ crosses 0 near s* (symmetric ±1 data around an empty gap), i.e. m before contact. The zero of h lies further toward the robot, where μ = −βσ.
- Filter purpose: beams nearly parallel to a wall would otherwise place free points within r of it.
- Per scan: ≤ 3 obstacle points per hit beam (2r/ds + 1), ≤ 15 free points per beam (d_max/ds).
- OE-CLBF (reproduction): z = p + (d_l − r)e_l, y = +1 per hit; z = p + d_max e_l, y = −1 per miss; plus z = p + (d_l − 0.3)e_l, y = −1 per hit.

## The map: memory, forgetting and uncertainty

Bayesian linear regression on fixed truncated Gaussian RBFs, stored in information form; one map per robot.

**Model**

$$
\begin{aligned}
f(z) &= w^\top \psi(z), \qquad \psi_k(z) = \exp\!\Big(-\frac{\lVert z - c_k\rVert^2}{2\ell^2}\Big)\,\mathbb{1}\big[\lVert z - c_k\rVert < 3\ell\big] \\
w &\sim \mathcal{N}(0,\, \sigma_p^2 I), \qquad y_n = f(z_n) + \epsilon_n, \quad \epsilon_n \sim \mathcal{N}(0,\, \sigma_n^2)
\end{aligned}
$$

**Posterior (information form)**

$$
\Lambda = \sigma_p^{-2} I + \sigma_n^{-2} \sum_n \psi(z_n)\psi(z_n)^\top, \qquad
\eta = \sigma_n^{-2} \sum_n \psi(z_n)\, y_n, \qquad
w \mid \mathcal{D} \sim \mathcal{N}(\Lambda^{-1}\eta,\; \Lambda^{-1})
$$

- Update with a scan S: add its terms to both sums. Additive and order-independent; no data stored.
- Sparsity: ψ(z) has ≤ 49 non-zeros (7 × 7 stencil of centres within 3ℓ), so a scan touches only nearby entries of Λ.
- Bump value at the cut-off: e^(−4.5) ≈ 0.011.

**Forgetting** (before each step's updates)

$$
\Lambda \leftarrow \lambda\Lambda + (1-\lambda)\,\sigma_p^{-2} I, \qquad \eta \leftarrow \lambda\eta, \qquad \lambda = e^{-\Delta t/\tau}
$$

- Implementation in O(1): store Λ = σ_p⁻²I + c·A, η = c·b; forgetting is c ← λc; new data are added to A, b scaled by 1/c; A, b are rescaled when c < 10⁻⁸.
- Weight of evidence from k steps ago: λ^k; at τ = 1 s, λ¹⁰ = e⁻¹.
- A point re-observed every step contributes in steady state Σ_k λ^k = 1/(1 − λ) ≈ 10.5 copies of its evidence; seen by n robots, ≈ 10.5n. All are treated as independent (see Information sharing).
- The prior is never forgotten: Λ ⪰ σ_p⁻²I, so σ never exceeds its prior value.

**Prior uncertainty** (no data): σ²(z) = σ_p²‖ψ(z)‖². With s = ℓ, ‖ψ(z)‖² ≈ π, so σ_prior ≈ 1.77 and h_unseen ≈ −(0 + 2 × 1.77) = −3.5.

**Storage and cost per robot:** dense A of K × K = 1575² doubles ≈ 19.8 MB; update cost O(points × 49²); forgetting O(1).

**Alternatives not used:** GP regression (cost grows with stored data); logistic likelihood (matches ±1 labels, but loses exact additive updates; not built).

## The safety function and the local window

**Local window.** For robot position p:

$$
\begin{aligned}
W(p) &= \{\, k : \lvert c_{k,x} - p_x \rvert \le w_{\text{win}},\; \lvert c_{k,y} - p_y \rvert \le w_{\text{win}} \,\} \quad (\lvert W \rvert \le 21^2 = 441) \\
\Lambda_w &= \Lambda_{W,W} = L L^\top \;(\text{Cholesky}), \qquad m_w = \Lambda_w^{-1}\, \eta_W, \qquad w_k = 0 \;\; \forall k \notin W
\end{aligned}
$$

Weights outside W are fixed at their prior mean (conditioned, not marginalised). One factorisation per robot per step, cached and reused by the sub-goal layer. w_win = 0.8 m (farthest query) + 2 × 3ℓ (support of a query point, plus the support of the weights coupled to it).

**Mean, uncertainty, safety value, gradient** (ψ = ψ_W(z), all bumps in W, untruncated):

$$
\begin{aligned}
\mu(z) &= \psi^\top m_w, \qquad \sigma^2(z) = \psi^\top \Lambda_w^{-1} \psi \\
h(z) &= -\big(\mu(z) + \beta\,\sigma(z)\big), \qquad h > 0 \Leftrightarrow \text{safe} \\
\nabla h(z) &= -\Big(J^\top m_w + \beta\, \frac{J^\top \Lambda_w^{-1} \psi}{\sigma(z)}\Big), \qquad J_{k,:} = \nabla\psi_k(z) = -\psi_k(z)\,\frac{z - c_k}{\ell^2}
\end{aligned}
$$

**Values in typical regions** (β = 2):

| Region | μ | σ | h |
|---|---|---|---|
| Well-seen free space | ≈ −1 | small | > 0: allowed |
| Mean boundary, s ≈ s* | 0 | small | −βσ < 0: not allowed; h = 0 lies where μ = −βσ, nearer the robot |
| Unseen space | 0 | ≈ 1.77 (prior) | ≈ −3.5: unknown = unsafe |
| Inside obstacles | > 0 (typically < 1) | small | < 0 |

**Window error** (measured against the full solve, 100,500 points within 0.8 m of 500 robot positions): |Δh| ≤ 0.019 at the robot (the only value the QP uses); max 0.838 elsewhere; median of per-position maxima 0.038; 68 safe/unsafe sign flips (0.07%).

## Information sharing between robots

**Messages per step:** robot j broadcasts (p_j, S_j), where S_j is its newest labelled scan. Robot i receives from N_i = {j ≠ i : ‖p_i − p_j‖ ≤ R_c}.

**Fusion at robot i** (after forgetting):

$$
\Lambda_i \mathrel{+}= \sigma_n^{-2} \sum_{j \in \{i\} \cup N_i} \; \sum_{(z,y) \in S_j} \psi(z)\psi(z)^\top, \qquad
\eta_i \mathrel{+}= \sigma_n^{-2} \sum_{j \in \{i\} \cup N_i} \; \sum_{(z,y) \in S_j} \psi(z)\, y
$$

| Design choice | Reason |
|---|---|
| Share scans, not maps | Exchanging (Λ, η) would re-count a scan each time it returns through another robot's map; a raw scan enters each map once per step |
| All neighbours, no attention | Additive Bayesian evidence; no selection network, no expert data, no offline training. Measured: OE-CLBF with all neighbours 20 → 44 collisions; UNISON with all neighbours 0 |
| Positions every step | Robot-pair CBFs use live p_j; independent of scans |
| Sharing switch | `share_scans=False` ingests only S_i (positions still shared); used for the sharing experiment |

**Known flaw: correlated evidence.** Successive scans of the same surface, by the same or different robots, are near-duplicates but enter as independent observations. For a surface seen by n robots every step, the steady-state effective count is ≈ n/(1 − λ) ≈ 10.5n, so σ shrinks roughly as 1/√(10.5n) as if all were independent. Consequences: the band μ ± βσ is too narrow to be a valid bound (`results/extra/band_coverage.md`), and a smaller σ_n² or a longer τ makes robots collide (development sweep; sensitivity table). σ_n² = 0.3 and τ = 1 s are the safety-tested settings that keep this in check.

## The sub-goal layer: getting out of dead ends

Called every N_s = 5 steps (0.5 s); its output q is the QP's target until the next call. Purpose: a CBF only blocks unsafe motion, so a robot steering straight at g stalls at a concave obstacle (deadlock).

$$
\begin{aligned}
\mathcal{C} &= \big\{\, \mathrm{clip}\big(p + \rho\,(\cos\theta_j, \sin\theta_j)\big) : \rho \in \{0.4, 0.8\},\; \theta_j = 2\pi j / 24 \,\big\} \;\cup\; \{\, g \;\text{if}\; \lVert g - p\rVert < 0.8 \,\} \\
\text{feasible}(c) &\iff \min_{s \in \{0.1,\, 0.28,\, 0.46,\, 0.64,\, 0.82,\, 1\}} h\big(p + s\,(c - p)\big) \ge h_{sg} \\
J(c) &= \lVert c - g\rVert + w_{\text{rev}} \cdot \big\lvert \{\, x \in H : \lVert x - c\rVert < r_{\text{rev}} \,\} \big\rvert \\
q &= \arg\min_{c \in \mathcal{C},\; \text{feasible}(c)} J(c), \qquad q = g \;\text{if no candidate is feasible}
\end{aligned}
$$

clip(·) keeps candidates in [r, 8 − r] × [r, 6 − r]; H = the robot's positions over the last 120 steps, every 5th (≤ 24 points).

- **Penalty:** each recent visit within 0.3 m of c costs as much as 0.6 m of extra distance, so a trap the robot keeps circling becomes expensive. In open space H never overlaps candidates ahead and J = ‖c − g‖ (greedy).
- **Safety:** candidates are checked with the same h as the controller, so unseen space (h ≈ −3.5) is never chosen. The layer only picks targets; the QP still enforces h ≥ 0 every step.
- **Deterministic:** no random sampling.
- **Weight in the result:** without it (target = g), UNISON had 75 obstacle collisions in 150 test episodes, against 0 with it (deadlock table).
- **Known gaps:** segment checks on the 0.8 m ring are 0.144 m apart (coarser than 0.75r); not complete (3 timeouts remain on test).

**OE-CLBF's exploration, for contrast:** triggered when the QP is infeasible, or the robot moved < 0.05 m in 10 steps while > 0.3 m from g; then for 20 steps it steers to random targets x ~ Uniform(disc of radius d_max), each kept ≤ 10 steps, rejected if h_SVM(x) ≤ 0 or the QP is infeasible (≤ 20 redraws).

## The controller: the shared CBF-CLF-QP

Unchanged from OE-CLBF. Single integrator ṗ = u, discretised p⁺ = p + uΔt. Each robot, each step, with target q (UNISON: sub-goal; OE-CLBF: goal or exploration target):

$$
\begin{aligned}
\min_{u \in \mathbb{R}^2,\; \delta \in \mathbb{R}} \quad & \lVert u\rVert^2 + \xi\,\delta^2 \\
\text{s.t.} \quad & \nabla h(p)^\top u \ge -k\, h(p) && \text{obstacle CBF (map)} \\
& 2\,(p - p_j)^\top u \ge -\tfrac{k_a}{2}\big(\lVert p - p_j\rVert^2 - D^2\big), \;\; D = 2r + \delta_a = 0.25\,\text{m} && \forall j \in N_i \\
& 2\,(p - q)^\top u - \delta \le -\varepsilon\, \lVert p - q\rVert^2 && \text{CLF, } V = \lVert p - q\rVert^2 \\
& n_k^\top u \le v_{\max}, \;\; n_k = \big(\cos\tfrac{2\pi k}{16}, \sin\tfrac{2\pi k}{16}\big),\; k = 0..15 && \text{speed}
\end{aligned}
$$

Then u ← u · min(1, v_max/‖u‖). Solver: OSQP, P = diag(2, 2, 2ξ), eps_abs = eps_rel = 10⁻⁶, ≤ 4000 iterations, polishing; statuses other than solved / solved-inaccurate → u = 0 (counted as infeasible).

**What each constraint guarantees (continuous time):**

- Obstacle: ḣ ≥ −kh ⇒ h(t) ≥ h(0)e^(−kt), so h(0) ≥ 0 ⇒ h(t) ≥ 0 for a fixed h.
- Robot pair: robot i enforces half; if j enforces the other half, ḣ_ij = ∇*{p_i}h_ij·u_i + ∇*{p_j}h_ij·u_j ≥ −k_a h_ij.
- CLF: V̇ ≤ −εV + δ; δ is soft (cost ξδ²), so progress yields to safety.

**What is not guaranteed:**

- Discrete time: h(p + uΔt) = h + Δt∇hᵀu + ½Δt²uᵀ∇²h(ξ)u ≥ (1 − kΔt)h − ½Δt²v_max²‖∇²h‖ = 0.9h − 0.00125‖∇²h‖. The curvature term is not bounded by the design; the label margin m absorbs it in practice.
- h changes every step (new data, forgetting), so "h fixed" in the CBF argument does not hold.
- Infeasible QP → u = 0: safe w.r.t. static obstacles only.

## How the parts combine to keep robots safe

Layers in series. None of them is a formal guarantee; the safety evidence is empirical (`results/tables/safety_stats.md`).

| Layer | What it guards against | How |
|---|---|---|
| Configuration space | The robot's body touching an obstacle | Obstacles are grown by the robot radius, so the map works with the robot's centre |
| Labelling gap | Driving right up to contact | The boundary is placed a margin m before contact |
| Uncertainty term | Driving into unseen or thinly seen space | βσ makes unknown space unsafe until scans fill it in |
| Controller (CBF) | Crossing the boundary | The QP only allows velocities that keep h from falling below zero |
| Robot-robot CBFs | Robots hitting each other | One pairwise constraint per neighbour, using live positions |
| Sub-goal layer | Pressing against obstacles for a long time while stuck | Keeps every robot moving toward a safe point instead |

**Weak points (measured or structural):**

| Weak point | Detail |
|---|---|
| Band not a valid bound | Inside obstacles μ stays < 1 (±1 step not representable) and σ is shrunk by correlated scans; safety-side coverage of μ + 2σ ≥ 1 falls to 0.61 at 5,000 readings, while the decision h ≤ 0 on unsafe points holds 0.98-1.00 |
| Corners | Beam tips are 2πd_max/L = 0.19 m apart at full range; one earlier test failure was a robot sliding along a rectangle corner |
| Discrete time | Overshoot term ½Δt²v_max²‖∇²h‖ not bounded (Controller) |
| Time-varying h | CBF argument assumes fixed h; the map changes every step |
| Window | Exact enough at p (≤ 0.019), not at sub-goal check points (≤ 0.838) |
| QP failure | u = 0; not safe against a moving neighbour |

## Changes made to the OE-CLBF reproduction

OE-CLBF's architecture is unchanged. One optional sensor model was added to its episode loop (`sim.py`) and used identically by both methods (`sensing.py`):

$$
\begin{aligned}
&\text{LiDAR update time } T_u: && \text{scan at step } t \iff \Big\lfloor \frac{t\,\Delta t}{T_u} \Big\rfloor > \Big\lfloor \frac{(t-1)\,\Delta t}{T_u} \Big\rfloor \quad (t = 0 \text{ always}) \\
&\text{LiDAR noise } \epsilon: && \tilde z_l = p + d_l e_l + n_l, \;\; n_l \sim \mathcal{U}[-\epsilon, \epsilon]^2 \;\text{(hit beams only)}, \;\; \tilde d_l = \lVert \tilde z_l - p \rVert,\; \tilde a_l = \angle(\tilde z_l - p)
\end{aligned}
$$

- Between scans: OE-CLBF keeps its last SVM; UNISON keeps forgetting but adds nothing; positions (robot CBFs) update every step.
- Noise seed = (episode seed, step): both methods see identical noise. A noisy hit stays a hit (range clipped below d_max).
- With T_u = Δt and ε = 0 the loop is bit-identical to the original (regression test against a frozen copy).
- In the code this ε is called `noise_beta` (the OE-CLBF paper's notation); it is a distance in metres, unrelated to the β in h.

Two hybrids (SVM + GAT with the sub-goal layer; UNISON's map with OE-CLBF's exploration) were built for attribution only; they are not part of either method. All other OE-CLBF details are the reproduction's own choices (see `docs/oeclbf_reproduction.md`).

## Limits of the architecture

Tested only in the shared setting: 8 single-integrator robots, 8 × 6 m, 6 static obstacles, ideal communication.

| Limit | Why it matters | What would lift it |
|---|---|---|
| Single-integrator robots | The CBF commands velocity directly; real robots with turning or acceleration limits need higher-order CBFs | Unicycle or double-integrator dynamics with a matching CBF |
| Static obstacles | Forgetting could follow slow change, but moving obstacles other than robots are not modelled or tested | Tests with moving obstacles; a shorter memory near them |
| Ideal communication and positions | Assumes every robot in range receives every scan at once, and every robot knows its position exactly | Delays, packet loss and localisation error in the model |
| Repeated evidence counted as new | The map can become overconfident about surfaces it sees often | A model of correlated scans, or a calibrated β |
| ±1 labels fitted by regression | The mean never reaches +1 inside obstacles, so the uncertainty band is not a true bound | A classification likelihood |
| Dense storage on a fixed grid | Each robot holds a 1,575 × 1,575 matrix (about 20 MB); this grows with the square of the area | Sparse or tiled storage for larger spaces |
| Compute | About 64 ms per robot per step in plain Python, against about 1.7 ms for the SVM | Profiling, then an optimised implementation (where the time goes has not been measured) |
| Deterministic behaviour | A robot that fails in a situation fails the same way every time; there is no randomness to escape a rare trap | Accepted for now; the sub-goal penalty is the only escape mechanism |
