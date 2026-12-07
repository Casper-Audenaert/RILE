# Lab 4: Presentation prep

## 0. Explained simply

### What's in this folder

| File | What it is |
|---|---|
| `Reinforcement_Learning___Lab_4.pdf` | The handout: the tasks and questions. |
| `RL_LAB_4.ipynb` | The notebook, executed: Mountain Car, value prediction with raw, polynomial and tile-coded features (MC and TD), then Sarsa control. |
| `mountaincar_greedy_fail.mp4`, `sarsa_mountaincar.mp4` | The two videos the notebook writes. |
| `SOLUTION.md` | What we added to the notebook, the results, and why they look like that. |
| `PREP.md` | This file: what to say and what you might be asked. |
| `STUDY_GUIDE.md` | Everything from scratch: the environment, features, MC/TD with weights, Sarsa, every real number in this lab, Q&A per cell, glossary and cheat sheet. |

### The concepts in everyday words

- **Mountain Car.** A car in a valley must reach a flag on the right hill. The engine is too weak to drive straight up. The trick: first drive up the *left* hill, roll back down with speed, and use that momentum. Every step costs −1, so faster = better.
- **State = (position, velocity).** Two numbers that can take any value, so there are infinitely many states.
- **Why no table?** You would need a row for every possible (x, v), and you would never land on exactly the same one twice. Instead we learn a **formula**: value ≈ w₁·feature₁ + w₂·feature₂ + … and only learn the weights w.
- **Features φ(s).** The numbers you feed into that formula. They decide which shapes the formula *can* make:
  - **Raw [1, x, v].** Only a flat, tilted plane, like a sheet of plywood.
  - **Polynomial [1, x, v, x², v², xv].** A curved bowl, like a bent sheet of plywood. Still smooth and global: bending one spot bends everything.
  - **Tile coding.** Lay several slightly shifted grids over the (x, v) map. A state "lights up" one tile per grid. Each tile has its own weight, like a mosaic. You can shape every small patch separately.
- **MC and TD with weights.** The same as Lab 3, but instead of updating one table cell, you nudge the weights of the features that were "on" for that state.
- **Generalisation.** With features, learning about one state also changes nearby states. With tiles, *only* nearby states; with polynomials, *all* states.
- **The catch.** You only learn where you have data. Tile coding is nearly perfect where the policy drives, and says "0" (it knows nothing) where it never goes.
- **Sarsa control.** Learn Q(s, a), the value of each of the 3 pedal choices, with tile coding. Act mostly greedily. The car discovers the rocking trick by itself.

### The whole lab in one paragraph

Pushing toward the goal never works: the car rocks in the valley forever. We evaluated a good "push with the motion" policy. A plane (raw features) or a parabola (polynomial) cannot follow its stepped value function. Tile coding is almost exact wherever the policy actually goes (an error of about 3 vs. 12–65 for the others) but returns 0 where it never goes. Finally, Sarsa with tile coding learns from scratch to rock back and forth and reaches the flag in about 100 steps, faster than the hand-made policy (119).

### The notebook, cell by cell

| # | Cell | What it does, in one line |
|---|---|---|
| 1 | Part 1 (text) | Explains the three Part 1 cells. |
| 2 | Setup | Creates MountainCar-v0, prints the spaces (Box([−1.2, −0.07], [0.6, 0.07]), Discrete(3)), defines `run_episode`, the naive "always push right" policy and `plot_trajectory`. |
| 3 | Naive policy plots | 200 steps, return −200. Position oscillates between −0.49 and −0.28; the phase plot is a closed ellipse. |
| 4 | Naive video | The car rocks in the valley and never gets out. |
| 5 | Part 2 (text) | Explains the reference value and why it's only possible here. |
| 6 | `good_policy` | Push in the direction of the velocity. |
| 7 | Reference value | Normalisation, `phi_raw`, `phi_poly`, and the brute-force reference V on a 31 × 31 grid (20 rollouts per point). |
| 8 | MC/TD raw and poly | Trains 4 combinations (8000 episodes each), prints RMSE (MC raw 42.52, TD raw 98.07, MC poly 60.35, TD poly 42.00) and plots the v = 0 slice: lines and parabolas vs. a stepped reference. |
| 9 | Part 3 (text) | Explains the Part 3 cells. |
| 10 | Tile coding + MC/TD | 16 tilings of 16 × 16, 10 000 episodes. RMSE MC 47.25, TD 47.50 (whole grid). |
| 11 | One slice (v0 = 0) | Tile estimate vs. reference along x. |
| 12 | **Added:** v0 = 0 and v0 = 0.05 | The two slices the handout asks about. |
| 13 | Visitation heatmap | Where `good_policy` goes in (x, v): a spiral outward from the start. |
| 14 | **Added:** log heatmap + slices | The same heatmap on a log scale with the v0 = 0 and 0.05 lines drawn on it. |
| 15 | Part 4 (text) | Explains the Part 4 cells. |
| 16 | Sarsa(0) training | 8 tilings of 12 × 12 per action, 8000 episodes, ε 0.2 → 0.01. Learning curve: 199 → 114 steps on average. |
| 17 | Sarsa video | 108 steps: small push right, up the left hill, then all the way to the flag. |
| 18 | **Added:** greedy test | 100 episodes each: naive 200 steps / 0%, good_policy 119.0 / 100%, Sarsa 100.3 / 100%. |

## 1. Opening (30 seconds)

> "Mountain Car: a continuous state (x, v), three actions (left, none, right), −1 per step, 200-step limit. The engine is weaker than gravity, so the car must rock back and forth. We evaluated a fixed good policy with linear function approximation, v̂ = wᵀφ(s), using raw, polynomial and tile-coded features, with MC and TD(0). Then we did control with Sarsa(0) and tile coding. The main lesson: the features decide what shapes v̂ *can* take, and the approximation is only good where the policy provides data."

## 2. Demo flow

| Step | Show | Say |
|---|---|---|
| 1 | Cell 3 plots + video | "Always pushing right: 200 steps, return −200. The phase plot is a closed loop: the same small orbit forever." |
| 2 | Cell 8 plot | "The reference is stepped: every extra swing costs about 40–80 steps. Raw gives a line, poly a parabola. Their shape is fixed by the features, so they can't follow the jumps." |
| 3 | Cell 8 RMSE | "MC raw 42.5, TD raw 98: with features this bad, TD's bootstrapping makes things worse." |
| 4 | Cell 10 RMSE | "Tile coding gives 47 over the *whole* grid; that looks no better. But…" |
| 5 | Cell 12 slices | "…at v = 0 it's perfect where the car turns around and 0 elsewhere. At v = 0.05 it's perfect on the final run-up." |
| 6 | Cell 14 heatmap | "That's exactly the visited spiral. On visited states the RMSE is 2.7 (MC) vs. 12 for poly and 27 for raw." |
| 7 | Cell 16 curve | "Sarsa: from 199 to 114 steps on average; failures from 40% to 0.2%." |
| 8 | Cell 17 video + cell 18 | "It learned the rocking trick: 100 steps, better than the hand-made policy's 119." |

## 3. Formulas to know by heart

- Dynamics: v_{t+1} = v_t + 0.001(a − 1) − 0.0025 cos(3x_t), x_{t+1} = x_t + v_{t+1}
- Linear value: v̂(s; w) = wᵀφ(s); its gradient with respect to w is φ(s).
- MC: w ← w + α(G_t − v̂(S_t; w))·φ(S_t)
- TD(0): δ = R + γv̂(S′; w) − v̂(S; w); w ← w + α·δ·φ(S)
- Sarsa: w ← w + α[R + γq̂(S′, A′; w) − q̂(S, A; w)]·φ(S, A)
- Tile coding step size: α = α₀ / (number of tilings), because each state has that many active features.
- RMSE = √(mean over grid of (v̂ − V_ref)²)

## 4. Numbers to remember

| | Value |
|---|---|
| Naive policy | 200 steps, return −200, 0% success |
| `good_policy` | 119.0 ± 3.5 steps, 100% |
| Reference V | −164 … −1, 31 × 31 grid |
| RMSE raw (MC / TD) | 42.5 / 98.1 |
| RMSE poly (MC / TD) | 60.4 / 42.0 |
| RMSE tile (MC / TD), whole grid | 47.3 / 47.5 |
| RMSE tile on **visited** states (MC / TD) | **2.7 / 3.5** (poly 12.2 / 36.6, raw 27.3 / 65.0) |
| Visited grid points | 273 of 961 (28%) |
| Tile coding (evaluation) | 16 tilings × 16 × 16 = 4096 features, 16 active |
| Tile coding (Sarsa) | 8 tilings × 12 × 12 × 3 actions = 3456 features |
| Sarsa learning curve | 199 → 152 (1000) → 120 (4000) → 114 (8000) steps |
| Sarsa greedy | 100.3 ± 9.5 steps, 100% |

## 5. Likely questions and answers

### Part 1

**What do the state variables mean?**
x is the horizontal position on the track, in [−1.2, 0.6]; the goal is at x ≥ 0.5. v is the velocity, in [−0.07, 0.07]; positive means moving right.

**What actions are there?**
0 = push left, 1 = no push, 2 = push right. In the dynamics, (a − 1) gives −1, 0 or +1 times 0.001.

**Why does the greedy "push right" strategy fail?**
The engine adds at most 0.001 per step, but gravity on the slope can subtract up to 0.0025 (the cos(3x) term). Pushing right while rolling backwards works against the swing, so no energy builds up. The car settles into a fixed swing between x ≈ −0.49 and −0.28.

**How do you read the phase plot?**
x on the horizontal axis, v on the vertical, one dot per step. A **closed ellipse** means a periodic orbit: the car repeats the same swing forever. A successful policy draws an **outward spiral** that grows each swing until it leaves the valley on the right.

**Why do we need function approximation?**
The state is continuous: there are infinitely many states and you never visit the exact same one twice. A table can't store them and can't generalise. With v̂ = wᵀφ(s), similar states share weights, so experience in one state teaches you about its neighbours.

### Part 2

**How are the raw and polynomial features built?**
First normalise x and v to [−1, 1]. Raw = [1, x, v]. Poly = [1, x, v, x², v², xv]. The 1 is the bias (a constant offset).

**Why does a linear function of these features restrict the shape so much?**
v̂ = wᵀφ can only be a weighted sum of the features. With [1, x, v] that is always a plane; with the quadratic terms always a quadratic surface. Learning only picks the weights, never the shape. And every weight affects every state: you can't lower one region without moving everything.

**Why do MC and TD both give the same "linear" or "quadratic" structure?**
Both learn weights for the same φ. The algorithm decides *which* plane or parabola, not the family. That's why each curve in the plot is a straight line or a parabola.

**Why don't they capture the true value well?**
The true value has steps and cliffs, one per extra swing. A state with just enough energy to make it is about −40; a neighbour that falls just short needs one more full swing, about −120. A global smooth function can't jump like that.

**Why is TD raw (98) so much worse than MC raw (42)?**
MC fits real returns, so it gives the best plane in the least-squares sense on the visited states. TD fits a target built from its own current estimates. With a bad plane those targets are wrong, and the error feeds itself. TD converges to the TD fixed point, which can be much worse than the best fit when the features are poor, and with γ = 1 nothing shrinks that gap.

**But TD poly (42) is better than MC poly (60). Why?**
That's the whole-grid RMSE. 72% of the grid is never visited, and there the parabolas just extrapolate. On the *visited* states MC poly is far better (12.2 vs. 36.6). MC's parabola fits the visited data better but happens to extrapolate worse. MC predicts **+27** at x = 0.6, v = 0, which is impossible.

**How is the reference computed, and why can't we usually do that?**
Reset the simulator to each of 31 × 31 grid states, roll out the policy 20 times, and average. That needs (1) a small state space you can grid and (2) a simulator you can set to any state. Real problems have neither.

**Why 20 rollouts if everything is deterministic?**
Here the policy and the physics are both deterministic, so the 20 rollouts are identical. With a stochastic policy or environment you would need the average.

### Part 3

**Why does tile coding approximate better?**
- Many small, overlapping tiles act like a fine grid: **local** features.
- Each region gets its own weights, so v̂ can follow steps and cliffs.
- It is still linear in w, so the updates are just as simple and stable as in Part 2.

**But its whole-grid RMSE (47) isn't better. How can that be?**
The grid includes states the policy never visits. Their tiles are never updated, so the weights stay 0 and v̂ = 0, while the truth there is about −70 to −130. On the 273 visited grid points the RMSE is **2.7** (MC) and **3.5** (TD).

**Why is it very accurate in some places and poor in others?**
Accuracy follows data. Weights only change for tiles the policy activates. Where the car drives often, the estimates are almost exact; where it never goes, they are the initial 0.

**How do the slices at v0 = 0 and v0 = 0.05 relate to the heatmap?**
- **v = 0** only happens where the car turns around: at the start (x ≈ −0.6 to −0.2) and at the top of the left hill (x ≈ −1.2 to −0.95). Exactly there the estimate is right (e.g. −124.9 vs. −123 at x = −0.5). Elsewhere on that line (x ≈ −0.9 to −0.7 and 0 to 0.45) it is 0.
- **v = 0.05** is the final run-up toward the goal, visited from x ≈ −0.85 to 0.5. There it matches within 1–2. To the left of −0.95, never reached at that speed, it is 0 instead of −25.

**What does this tell you about function approximation in RL?**
- MC and TD minimise error weighted by the on-policy state distribution. They are good where the policy goes and say nothing about elsewhere.
- Local features don't extrapolate; global features extrapolate but often wrongly.
- In control this matters: when the policy changes, it moves into states whose values were never learned. That is why exploration (and coverage) matters so much.

**Why α = 0.2 / N_TILINGS?**
Each state has N_TILINGS active features, so one update changes v̂(s) by about α·N·δ. Dividing by N keeps the effective step per state at 0.2.

**What are the trade-offs in the number of tilings and tiles?**
More tiles or tilings give a finer resolution, but more weights to learn, slower updates, and less generalisation (each tile sees less data). Fewer give coarser estimates but learn faster.

**Why is MC ≈ TD with tile coding?**
With good features the bootstrapped targets are good, so TD's bias is small. TD is still slightly worse (3.5 vs. 2.7) because its targets are estimates that are still moving.

**Why does the v0 = 0 slice show about −36 at x = 0.6?**
A quirk of this implementation: `% 1.0` wraps the shifted coordinates, so the right-most tiles share weights with the left-most ones. x = 0.6 "borrows" the value of x = −1.2 (−39).

### Part 4

**How does Sarsa with tile-coded Q differ from Parts 2–3?**
- Parts 2–3 do **prediction**: fixed policy, learn V(s).
- Part 4 does **control**: learn Q(s, a) with one block of tile weights per action, act ε-greedily on it, and the policy improves as Q improves. On-policy: the target uses the action actually taken next.
- The data distribution keeps changing because the policy changes.

**Why Q and not V?**
To choose an action without a model you need to compare actions: argmax_a Q(s, a). With V alone you would need to know where each action leads.

**Why is steps per episode a good performance measure?**
Reward is −1 per step, so return = −steps. Fewer steps is exactly the objective, and 200 means failure.

**Why does the curve stay noisy even late in training?**
Random start positions (some starts need an extra swing), remaining ε-exploration, and the constant α that keeps the weights moving. Watch the moving average: 199 → 114.

**What does the video show?**
A short push right, then back up the left hill to build speed, then one big swing to the flag in 108 steps. The rocking behaviour that "push right" never finds. In a greedy test it averages 100 steps, faster than good_policy (119).

**How can it explore with such a small ε?**
Optimistic initialisation. Weights start at 0, while all true values are around −100. Every action it hasn't tried much still looks better than the ones it has, so it tries them.

**Why semi-gradient?**
The target R + γq̂(S′, A′; w) also depends on w, but we don't differentiate through it; we treat it as a fixed number. That's why it's called semi-gradient.

## 6. Traps to avoid

- **Don't say "tile coding has a higher RMSE so it's worse".** Split visited vs. never visited: 2.7 vs. 56.
- **"Linear function approximation" means linear in the weights w, not in the state.** Tile coding and poly are nonlinear in (x, v) and still linear in w.
- Actions: **0 = left, 1 = none, 2 = right.**
- Values are **negative** (−1 per step); the closer to 0, the better. Unvisited tile values of 0 are *not* "good", they are "unknown".
- γ = 1 is fine because every episode ends within 200 steps.
- The reference V is only possible because we can reset the simulator to any (x, v).
