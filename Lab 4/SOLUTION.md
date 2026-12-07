# Lab 4: Linear Function Approximation on Mountain Car (solution notes)

## What was changed in the notebook

All algorithms were already implemented. The notebook was run end to end locally (Python 3.11, `gymnasium==1.0.0`, about 2.5 minutes) and saved with its outputs. The environment is not seeded, so a rerun gives slightly different numbers; the patterns stay the same.

Three small cells were added (each starts with `# === Added:`) so the handout's questions can be answered from the notebook itself:

1. **Cell 12: the two slices the handout names**, v0 = 0 and v0 = 0.05, plotted one after the other. The original cell only shows one v0 at a time.
2. **Cell 14: the visitation heatmap on a log scale**, with the v0 = 0 and v0 = 0.05 lines drawn on it. You can then read off directly which parts of each slice are visited.
3. **Cell 18: a greedy test of the learned Sarsa policy** on 100 episodes, next to the two hand-made policies, so "the learned policy is better" is a number and not just a video.

One more fix: in cell 2, `!pip install gymnasium[classic_control]` was changed to `!pip install "gymnasium[classic_control]"`. Without the quotes, zsh treats the brackets as a file pattern and the install fails (on Colab, bash accepts both).

## Part 1: Exploring Mountain Car

- **State.** s = (x, v): position x ∈ [−1.2, 0.6] and velocity v ∈ [−0.07, 0.07], both continuous. The goal is at x ≥ 0.5.
- **Actions.** Discrete(3): 0 = push left, 1 = no push, 2 = push right.
- **Reward.** −1 per step until the goal. The episode is cut off after 200 steps.
- **Dynamics.** v ← v + 0.001(a − 1) − 0.0025 cos(3x), then x ← x + v. The engine (±0.001) is weaker than gravity on the slope (up to 0.0025), so you cannot drive straight up.
- **The naive policy** ("goal is to the right → always push right") fails. All 200 steps, return −200, and over 100 test episodes it reaches the goal 0% of the time.
  - The car rocks between x ≈ −0.49 and x ≈ −0.28 with |v| ≤ 0.009, the same small swing every time.
  - The **phase plot** (x against v) is a **closed ellipse**: the car repeats exactly the same orbit forever. Pushing right while rolling *back* fights the motion, so no energy is ever added.
- **Why the greedy idea fails.** To reach the right hill you must first go *away* from the goal, up the left hill, to build momentum. A policy that only looks at "where is the goal" cannot discover this.
- **Why function approximation.** The state is continuous, so there are infinitely many states. A table would need one entry per state, and you would never visit the same exact (x, v) twice. We need v̂(s; w) = wᵀφ(s), where nearby states share weights (generalisation).

## Part 2: Raw and polynomial features

**The policy evaluated.** `good_policy`: push in the direction of motion (right if v ≥ 0, else left). This pumps energy into every swing. It reaches the goal in **119.0 ± 3.5 steps, 100% of the time**.

**Reference.** V(x, v) on a 31 × 31 grid, by resetting the simulator to each (x, v) and rolling out 20 times.
- Values range from −164 to −1 (mean −49.8).
- The policy and the dynamics are both deterministic, so the 20 rollouts from one grid point are identical. The "MC average" here is really one exact rollout.

**Features (on state normalised to [−1, 1]).**
- Raw: φ = [1, x, v], 3 weights, giving a **plane**.
- Polynomial: φ = [1, x, v, x², v², xv], 6 weights, giving a **quadratic surface** (bowl or saddle).

**RMSE vs. the reference (all 961 grid points; 8000 episodes each).**

| | MC | TD(0) |
|---|---|---|
| Raw [1, x, v] | 42.52 | **98.07** |
| Poly (2nd order) | 60.35 | 42.00 |

**What the slice at v = 0 shows.**
- The reference is **step-shaped**: about −39 at the left wall, a sudden drop to −133 at x ≈ −0.85, a plateau around −110 to −120, another step up to about −75, and a final steep rise to 0 near the goal.
- Raw features give a **straight line** (MC from −54 to −91; TD from −86 to −170).
- Poly features give a **parabola** with its minimum around x ≈ −0.45. MC poly even predicts **+27** at x = 0.6, which is impossible because every value is ≤ −1.

**Why these shapes.**
- v̂ = wᵀφ(s) is a linear combination of the features. With [1, x, v], every possible v̂ is a plane, whatever w is. With the quadratic terms, every v̂ is a quadratic surface. Learning only chooses *which* plane or parabola. So MC and TD both give "linear-looking" or "quadratic-looking" curves: the feature set fixes the shape before any learning happens.
- The true value function is full of **jumps**, one per extra swing needed. A state that just barely has enough energy to reach the goal is worth about −40; a nearby state that falls just short must do a whole extra swing, about −120. A global plane or parabola cannot bend sharply in one spot without changing everywhere else. Every weight affects every state.

**Why TD raw is so much worse than MC raw (98 vs. 42).**
- MC regresses on real returns, so it finds the best plane for the states it visits.
- TD regresses on its *own* estimate of the next state. With features this poor, the bootstrapped targets are themselves wrong, and the error feeds back on itself. TD converges to the *TD fixed point*, not to the best fit; with γ = 1 nothing damps that extra error.
- With poly features, TD's global RMSE is lower than MC's (42 vs. 60). But on the states the policy actually visits, MC is much better (12.2 vs. 36.6; see the table in Part 3). The grid RMSE also counts the 72% of states the policy never visits, where the fitted parabola just extrapolates, and MC's parabola happens to extrapolate worse.

## Part 3: Tile coding

**Setup.** 16 tilings × 16 × 16 tiles = 4096 binary features, of which 16 are active for any state. Each tiling is shifted by a fraction of a tile. α = 0.2/16, 10 000 episodes.

**Overall RMSE:** MC **47.25**, TD(0) **47.50**. That is *not* better than raw or poly on the whole grid. The breakdown shows why:

| RMSE | MC tile | TD tile | MC poly | TD poly | MC raw | TD raw |
|---|---|---|---|---|---|---|
| **Visited** grid points (273 of 961 = 28%) | **2.74** | **3.55** | 12.19 | 36.62 | 27.29 | 64.96 |
| Never-visited grid points | 55.8 | 56.1 | 70.9 | 44.0 | 47.2 | 108.4 |

- **In the visited part of the state space, tile coding is almost exact**: an RMSE of about 3 on values between −1 and −164. That is 4× better than poly and 10× better than raw.
- **Where the policy never goes, tile coding predicts exactly 0.** The weights start at 0, and tiles that are never active are never updated. The true values there are often −70 to −130, which explains the large global RMSE.

**Why tile coding fits so much better where there is data.**
- Each tile only affects a small neighbourhood: **local generalisation**. Updating the weights for a state near the left wall changes nothing near the goal.
- Many overlapping, shifted tilings act like a fine grid with smooth transitions. A linear function of these 4096 features can follow the jumps in the value function. The features carry the nonlinearity, and the learning stays a simple linear update.

**The slices vs. the heatmap (cells 12 and 14).**
- **The heatmap** shows a **spiral**. Every episode starts near x ∈ [−0.6, −0.4], v = 0 (the bright centre blob). Each swing goes further out in (x, v), and the last swing runs at v ≈ 0.04–0.06 from the left hill to the goal. Everything off this spiral is dark. 273 of 961 grid points are ever visited.
- **v0 = 0.** The car only has v ≈ 0 where it *turns around*: at the start (x ≈ −0.6 to −0.2) and at the top of the left hill (x ≈ −1.2 to −0.95). The approximation is **excellent exactly there** (for example −124.9 vs. −123 at x = −0.5, and −38.7 vs. −39 at x = −1.2). It is **0** (wrong by up to 130) at x ≈ −0.9 to −0.7 and x ≈ 0 to 0.45, where the car never stands still.
- **v0 = 0.05.** This is the final run-up. It is visited from x ≈ −0.85 all the way to the goal, and there the approximation matches the reference to within 1–2. For x < −0.95 (never reached at that speed) it is 0 instead of about −25.
- In between there are short **ramps**. A tile is several grid cells wide, so the edge of a visited region partially shares tiles with the unvisited region next to it.

**What this says about function approximation in RL.** The approximation is only as good as the data. MC and TD minimise the error **weighted by how often the policy visits each state** (the on-policy distribution μ), not over the whole state space. Local features (tiles) are accurate where data exists and know nothing elsewhere. Global features (polynomials) extrapolate everywhere, but often badly. For control this matters: a policy that changes will move into states whose values were never learned.

**A quirk to know.** The tile coder wraps the shifted coordinates with `% 1.0`, so tiles at the far right edge (x ≈ 0.55–0.6) share weights with tiles at the far left edge (x ≈ −1.2). That is why the v0 = 0 slice shows about −36 at x = 0.6, copied from the left wall's −39, instead of the true −1.

**MC vs. TD with tile coding.** They are almost identical (2.7 vs. 3.6 on visited states). With good features, bootstrapping does little harm. TD is slightly worse because its targets use estimates that are still settling; MC uses the real (here deterministic) returns.

## Part 4: Sarsa(0) control with tile coding

**Setup.**
- 8 tilings × 12 × 12 tiles per action, so **3 × 1152 = 3456 features**: one separate block of weights per action.
- q̂(s, a; w) = wᵀφ(s, a).
- α = 0.3/8, γ = 1, ε-greedy with ε decaying exponentially from 0.2 to 0.01 (time constant 4000 episodes), 8000 episodes.

**Learning curve (100-episode moving average of steps per episode).**

| Episode | 100 | 500 | 1000 | 2000 | 4000 | 6000 | 8000 |
|---|---|---|---|---|---|---|---|
| Avg. steps | 199 | 155 | 152 | 134 | 120 | 120 | **114** |

- In the first 500 episodes, 40% of episodes hit the 200-step limit (failure). In the last 500, only 0.2% do.
- Individual episodes still range from about 85 to 200: random start positions plus remaining ε-exploration. The trend matters, not single episodes.

**Greedy test, 100 episodes (cell 18).**

| Policy | Steps | Reached goal |
|---|---|---|
| Greedy to goal (Part 1) | 200.0 ± 0.0 | 0% |
| `good_policy` (Parts 2–3) | 119.0 ± 3.5 | 100% |
| **Sarsa greedy (learned)** | **100.3 ± 9.5** | **100%** |

The learned policy beats the hand-made "push with the motion" heuristic by about 19 steps.

**Video (108 steps).**
1. A short push to the right first.
2. It rolls back and drives **up the left hill** (t ≈ 50–70) to build speed.
3. It swings through the valley and up the right hill to the flag.

So it does about one and a half swings: the **rocking** behaviour that the greedy policy could never find.

**How this differs from Parts 2–3.**
- Parts 2–3 do **prediction**: the policy is fixed and we estimate V(s).
- Part 4 does **control**: we estimate Q(s, a) for each action, act ε-greedily on it, and the policy improves as Q improves. The data distribution changes as the policy changes.
- The update is semi-gradient Sarsa: w ← w + α[r + γq̂(s′, a′) − q̂(s, a)]·φ(s, a), with a′ the action actually taken next (on-policy).

**Why steps per episode is a good measure.** Every step gives −1, so the return equals −(number of steps). Fewer steps is exactly a higher return, and 200 steps means failure. It is the objective itself, in units that are easy to read.

**Why it works with ε that small.** The weights start at 0, while every true value is negative (about −100). So every untried action looks *better* than the tried ones ("optimistic initialisation"). The agent therefore explores systematically even when ε is small.
