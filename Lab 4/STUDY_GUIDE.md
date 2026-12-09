# Lab 4 study guide: Mountain Car and linear function approximation from start to finish

Read it top to bottom once. After that, Part 6 (the cheat sheet) is enough for a quick refresh. **New to RL or short on time? Start with Part 0.** It explains everything in plain words with the real numbers from our run.

0. The simple version: the concepts, how each part works, what every output means
1. Reward, return and value in Mountain Car
2. The methods explained simply: features, MC/TD with weights, tile coding, Sarsa
3. What each value is in this lab (the real numbers)
4. The notebook cell by cell, with the questions he could ask
5. Glossary
6. Cheat sheet

---

## Part 0. The simple version (start here)

### 0.1 The big idea in one paragraph

In Lab 3 the computer kept a **list** (a table) with one score per square of the map. In Mountain Car, the situation is "position and speed", and those can be *any* decimal number, so there are infinitely many situations. A list is impossible. Instead the computer learns a **formula**: "how good is this situation ≈ a weighted sum of some numbers describing it". The lab shows three things:
1. The kind of formula you pick decides what it can learn.
2. A formula only becomes accurate where the car actually drives.
3. With a good formula, the car can teach itself to drive up the mountain.

### 0.2 The concepts in plain words

| Concept | Plain meaning | In this lab |
|---|---|---|
| Agent | The one making decisions | The driver of the car |
| State | The situation right now | (position x, speed v) |
| Action | What you can do | Push left / do nothing / push right |
| Reward | Points for one step | Always **−1** per step, so you want to finish fast |
| Return | Total points in one attempt | −(number of steps). 100 steps = −100; failure = −200 |
| Episode | One attempt from start to finish | Ends at the flag or after 200 steps |
| Policy | The driver's rule: "in this situation, do that" | "Always push right" (bad), "push with your motion" (good), the learned Sarsa policy (best) |
| Value V(s) | "How many points can I still expect from here?" | −(steps still needed). **Closer to 0 = better** |
| Q-value Q(s, a) | The same, but for one specific action | Used in Part 4 to choose the pedal |
| Function approximation | Learn a formula instead of a list | v̂ = w₁·φ₁ + w₂·φ₂ + … |
| Feature φ | A number that describes the situation | x, v, x², or "is the car in tile 37?" |
| Weight w | The knob the computer turns while learning | 3, 6, 4096 or 3456 knobs, depending on the part |
| Generalisation | Learning about one situation also changes nearby ones | Saves a lot of time, but can also spread mistakes |
| Prediction | "How good is this fixed strategy?" | Parts 2 and 3 |
| Control | "Find the best strategy" | Part 4 |
| MC (Monte Carlo) | Play the whole attempt, then learn from the real total | Waits for the end, but uses the true score |
| TD (temporal difference) | Learn after every step, using your own guess for the rest | Faster, but if your guesses are bad, it learns from bad guesses |
| Tile coding | Lay many shifted grids over the map; each tile gets its own knob | A mosaic that can take any shape |
| RMSE | The average size of the error (in steps) | 3 = almost perfect, 50 = very wrong |
| Visitation | How often the car is in each situation | The heatmap |
| ε-greedy | Usually do the best thing, sometimes something random to explore | ε goes from 0.2 down to 0.01 |

### 0.3 How each part works, step by step

**Part 1: try a dumb strategy.**
1. Rule: "the flag is on the right, so always push right."
2. Let the car drive for one attempt and record position and speed.
3. **Result:** the car just rocks back and forth between −0.49 and −0.28 and never gets close to the flag (0.5). It fails in 100 of 100 attempts.
4. **Why:** the engine is weaker than gravity on the slope. You must first go *away* from the flag (up the left hill) to build speed, like on a swing.

**Part 2: estimate "how good is each situation" with a simple formula.**
1. Take a good fixed strategy: "push in the direction you're already moving". It reaches the flag in 119 steps every time.
2. Compute the **true answer** the slow way: put the car in 961 different situations (a 31 × 31 grid) and simply drive to see how many steps it takes. This is the "answer key".
3. Let the computer learn a formula by watching 8000 attempts, with MC and with TD.
   - **Raw formula** [1, x, v]: can only make a flat, tilted surface (a straight line in the plot).
   - **Polynomial formula** [1, x, v, x², v², xv]: can only make a smooth bowl (a U-shape in the plot).
4. Compare the formula with the answer key (RMSE).
5. **Result:** both are bad (errors of 42 to 98 steps). The true answer looks like a **staircase**: one sudden jump for each extra swing the car needs. A line or U-shape cannot jump.

**Part 3: a better formula, tile coding.**
1. Put 16 grids of 16 × 16 tiles over the map, each grid shifted a little. That gives 4096 tiles, each with its own knob.
2. Any situation falls into 16 tiles (one per grid). Its value = the sum of those 16 knobs.
3. Learn with MC and TD again (10 000 attempts).
4. **Result:** where the car actually drives, the formula is almost perfect (error 2.7 to 3.5 steps). Where it never drives, the knobs are never touched, stay at 0, and the formula says "0", which means "I don't know".

**Part 4: let the car learn to drive (Sarsa).**
1. Now the computer learns a score for every **pedal** in every situation (Q-values), again with tile coding.
2. Each step: usually press the pedal with the best score, sometimes a random one (ε-greedy).
3. After each step, nudge the knobs: "was this better or worse than I expected?"
4. Repeat for 8000 attempts.
5. **Result:** it discovers the swinging trick on its own and needs about **100 steps**, better than our hand-made strategy (119).

### 0.4 What every output means, with our numbers

| Output | What you see | What it means |
|---|---|---|
| Printed spaces | `Box([-1.2, -0.07], [0.6, 0.07])` and `Discrete(3)` | The state is 2 decimal numbers within those limits; there are 3 pedals |
| Position plot (Part 1) | A wave that never reaches the red line at 0.5 | The car never gets to the flag |
| Velocity plot (Part 1) | A tiny wave, at most ±0.009 | It never builds up real speed (max is 0.07) |
| Phase plot (Part 1) | A **closed oval** | The car repeats the same rocking loop forever. A working strategy would make a **growing spiral** |
| Naive video | The car rocks in the valley for 200 steps | Same as the plots: failure |
| RMSE printout (Part 2) | Raw: MC 42.5, TD 98.1. Poly: MC 60.4, TD 42.0 | On average the formula is off by 42 to 98 steps. All bad |
| Slice plot v = 0 (Part 2) | Black staircase (the truth) vs. straight lines (raw) and U-curves (poly) | The formula's shape is fixed by the features; it can never follow the jumps. MC poly even predicts **+27** at the goal, which is impossible (every value is negative) |
| RMSE printout (Part 3) | Tile: MC 47.3, TD 47.5 | Looks no better… but this counts the whole map, including the 72% the car never visits |
| Split RMSE (our extra analysis) | Visited: **2.7 / 3.5**. Never visited: 56 | Nearly perfect where it has data, clueless elsewhere |
| Slice plots v0 = 0 and v0 = 0.05 (Part 3) | The coloured lines lie **on** the black line in some places and drop to **0** in others | Places on the line = the car went there. Places at 0 = never visited |
| Heatmap (Part 3) | A bright **spiral** on a dark background | The path of the car: start in the middle, each swing wider, last arc fast to the right. Bright = often there, dark = never |
| Log heatmap with lines (added) | The same spiral, easier to see, with the two slices drawn on it | Where a line crosses a bright part, the slice plot is accurate; where it crosses dark, the slice plot shows 0 |
| Sarsa learning curve (Part 4) | Steps per attempt: starts at 200, the orange average drops 199 → 152 → 120 → 114 | It is learning. Lower = better. Failed attempts go from 40% to 0.2% |
| Sarsa video | 108 steps: small push right, back up the left hill, one big swing to the flag | It discovered the swing trick by itself |
| Greedy test table (added) | Naive 200 (0%), good 119 (100%), Sarsa **100.3 (100%)** | The learned strategy beats our hand-made one by about 19 steps |

**How to read a value:** values are always negative here. −20 means "about 20 steps to go" (good situation). −130 means "about 130 steps, you need an extra swing" (bad situation). **0 never means "great"**: with tile coding it means "never been here".

### 0.5 The story in five sentences

1. Pushing straight at the goal fails; you have to swing.
2. There are too many situations for a list, so we learn a formula.
3. Simple formulas (line, U-shape) are too stiff to follow the staircase-shaped truth.
4. Tile coding (a mosaic) is nearly perfect, but only where the car has actually been.
5. With tile coding, Sarsa learns the swing trick on its own and beats our hand-made strategy (100 vs. 119 steps).

---

## Part 1. Reward, return and value in Mountain Car

### 1.1 The game

A car sits in a valley between two hills. The flag is on top of the right hill (x ≥ 0.5). The engine is **too weak** to drive straight up. You must first drive up the **left** hill, roll back down, and use that speed to get up the right hill.

| RL word | Mountain Car |
|---|---|
| Agent | The driver |
| State | (x, v): position in [−1.2, 0.6], velocity in [−0.07, 0.07]. **Continuous** |
| Action | 0 = push left, 1 = no push, 2 = push right |
| Environment | `gymnasium` MountainCar-v0 |
| Start | x random in [−0.6, −0.4], v = 0 (valley bottom) |
| End | x ≥ 0.5 (goal), or 200 steps (time limit) |

### 1.2 The physics in one line

v ← v + 0.001·(a − 1) − 0.0025·cos(3x), then x ← x + v.

- The engine adds at most **0.001** per step.
- Gravity on the slope (the cos term) can subtract up to **0.0025** per step.

So gravity wins on steep slopes. **Tiny example:** at the valley bottom x = −0.5 (cos(−1.5) ≈ 0.07), pushing right gives v = 0.001 − 0.0025·0.07 ≈ 0.0008. Each step you only gain a tiny bit of speed, and on the slope gravity takes it back.

### 1.3 Reward and return

- **Reward:** **−1** every step until the goal.
- **Return:** −(number of steps). Reaching the goal in 100 steps gives −100; failing gives −200.
- **Value V(s):** −(expected number of steps to reach the goal from s with this policy). **Closer to 0 is better.**
- γ = 1 is fine because every episode ends within 200 steps.

### 1.4 Why the value function looks like stairs

The policy in Parts 2–3 is "push in the direction you're moving". From each state, the number of swings needed to escape is a whole number:
- Enough energy → straight to the goal: about −40.
- Just not enough → one more full swing: about −120.

Two states very close together can need a different number of swings. So the true V has **jumps**, a staircase over (x, v). That is what makes it hard to approximate.

### 1.5 Why we need function approximation

(x, v) are real numbers: there are infinitely many states, and you'll never hit the exact same one twice. A table is impossible. Instead:

> v̂(s; w) = wᵀφ(s) = w₁·φ₁(s) + w₂·φ₂(s) + …

We choose the **features φ(s)** and learn the **weights w**. Similar states have similar features, so they share what is learned (**generalisation**).

---

## Part 2. The methods explained simply

### 2.1 Features decide the possible shapes

The formula is "linear" because it's a weighted *sum*. It is linear in **w**, not necessarily in x and v. Which shapes v̂ can take depends entirely on φ:

| Features | φ(s) | v̂ can only be… | Picture |
|---|---|---|---|
| Raw | [1, x, v] | a flat tilted **plane** | A sheet of plywood |
| Polynomial | [1, x, v, x², v², xv] | a **quadratic surface** (bowl / saddle) | A bent sheet |
| Tile coding | thousands of 0/1 tile indicators | almost **any shape**, patch by patch | A mosaic |

(x and v are first scaled to [−1, 1] so that both have the same size.)

Raw and poly are **global**: each weight affects *every* state. Lower the value on the left and the right moves too.

### 2.2 MC with weights

Lab 3's MC: V(s) ← V(s) + α(G − V(s)). Now there is no V(s) cell to change, so you change the **weights of the features that were on**:

> w ← w + α·(G − v̂(s))·φ(s)

**Tiny example (raw):** φ(s) = [1, 0.2, −0.5], w = [0, 0, 0], so v̂ = 0. The real return was G = −100, α = 0.001.
Error = −100. w ← w + 0.001·(−100)·[1, 0.2, −0.5] = [−0.1, −0.02, +0.05]. Every state's estimate changes a little, in the direction that makes this one more correct.

### 2.3 TD(0) with weights

> δ = r + γ·v̂(s′) − v̂(s), w ← w + α·δ·φ(s)

The same as Lab 3's TD, but the target r + v̂(s′) now comes from the **formula**. If the formula is bad everywhere (raw features), the targets are bad too, and the errors feed on each other. That's why TD raw (RMSE 98) is much worse than MC raw (42).

### 2.4 Tile coding

**One tiling** = one grid laid over the (x, v) map, here 16 × 16 tiles. A state lies in exactly one tile → that tile's feature is 1, all others 0.

**Many tilings** = 16 grids, each shifted a little. A state lights up **16 tiles** (one per grid). Its value = the sum of those 16 weights.

**Tiny example (1D, 2 tilings of width 1, second shifted by 0.5):**
- x = 0.3 → tiling A tile [0, 1), tiling B tile [−0.5, 0.5)
- x = 0.7 → tiling A tile [0, 1), tiling B tile [0.5, 1.5)

The two states share one tile (generalisation) but not both (discrimination). More tilings give a finer resolution with smooth overlap.

Why it's good:
- **Local generalisation:** updating one state only changes nearby states.
- **Nonlinear shapes:** patches can take any value, so v̂ can follow stairs.
- **Still linear in w:** the updates are the same simple MC/TD rules. Only 16 features are on, so each update is cheap.

**Step size:** α = 0.2 / 16, because 16 features are on at once. Each update moves v̂(s) by about 0.2·error.

**Downside:** a tile that is never visited is never updated. Its weight stays **0**, so v̂ = 0 there ("I don't know", not "great").

### 2.5 Why "only where you have data"

MC and TD minimise the error **on the states the policy visits** (weighted by how often). The plotted RMSE is computed over the **whole grid**. For tile coding these two disagree a lot: nearly perfect on the visited spiral, 0 elsewhere.

### 2.6 Sarsa with tile coding (control)

Now we want the best policy, so we learn **Q(s, a)**, one value per action:
- φ(s, a) = the tile features of s, placed in the **block of that action**: 3 blocks of 1152 → 3456 weights.
- q̂(s, a) = wᵀφ(s, a).
- Act **ε-greedily**: usually argmax_a q̂(s, a), sometimes random.
- Update (semi-gradient Sarsa): w ← w + α·[r + γ·q̂(s′, a′) − q̂(s, a)]·φ(s, a), with a′ the action actually taken next.

"Semi-gradient": the target also depends on w, but we treat it as a fixed number.

**Optimistic start:** all weights start at 0, while every true Q is about −100. So every action the agent hasn't tried much looks better than the ones it has. That pushes it to try them, even with a small ε.

---

## Part 3. What each value is in this lab

### 3.1 Part 1: the naive policy (always push right)

| | Value |
|---|---|
| Episode length | 200 (time limit) |
| Return | −200 |
| Position range | −0.49 … −0.28 |
| Max \|velocity\| | ≈ 0.009 |
| Phase plot | Closed ellipse (the same orbit forever) |
| 100 test episodes | 200 steps, 0% success |

### 3.2 The policy evaluated in Parts 2–3

`good_policy`: right if v ≥ 0, else left. **119.0 ± 3.5 steps, 100% success.**

### 3.3 Reference value (31 × 31 grid, 20 rollouts each)

Range **−164 … −1**, mean −49.8. The slice at v = 0:

```
x      -1.2  -1.0  -0.8  -0.7  -0.5  -0.3  -0.1   0.1   0.2   0.4   0.6
V_ref   -39   -42  -133  -112  -123   -84   -73   -71   -73   -23    -1
```

At the left wall with v = 0 you only need one push right: −39. At x = −0.8 you don't have enough height yet and need an extra swing: −133.

Slice at v ≈ 0.05 (already fast, moving right):

```
x      -1.2  -1.0  -0.8  -0.7  -0.5  -0.3  -0.1   0.1   0.2   0.4   0.6
V_ref   -27   -24   -23   -24   -23   -20   -15   -10    -6    -2    -1
```

### 3.4 Part 2 results (8000 episodes each)

| | MC | TD(0) |
|---|---|---|
| RMSE raw | 42.52 | 98.07 |
| RMSE poly | 60.35 | 42.00 |

Estimates on the v = 0 slice:

```
x        -1.2  -1.0  -0.8  -0.7  -0.5  -0.3  -0.1   0.1   0.2   0.4   0.6
MC raw    -54   -57   -61   -65   -69   -72   -76   -80   -83   -87   -91   (a straight line)
TD raw    -86   -94  -102  -111  -119  -128  -136  -144  -153  -161  -170   (a steeper line)
MC poly   -35   -62   -81   -93   -98   -95   -85   -68   -44   -12   +27   (parabola; +27 is impossible)
TD poly   -35   -67   -92  -109  -119  -121  -115  -102   -81   -52   -16   (parabola)
```

### 3.5 Part 3 results (tile coding, 10 000 episodes)

| RMSE | MC tile | TD tile | MC poly | TD poly | MC raw | TD raw |
|---|---|---|---|---|---|---|
| Whole grid | 47.25 | 47.50 | 60.35 | 42.00 | 42.52 | 98.07 |
| **Visited** (273 of 961 points) | **2.74** | **3.55** | 12.19 | 36.62 | 27.29 | 64.96 |
| Never visited | 55.8 | 56.1 | 70.9 | 44.0 | 47.2 | 108.4 |

Tile estimates on the slices:

```
x            -1.2  -1.0  -0.8  -0.7  -0.5  -0.3  -0.1   0.1   0.2   0.4   0.6
V_ref v=0     -39   -42  -133  -112  -123   -84   -73   -71   -73   -23    -1
MC tile v=0   -39   -42     0   -45  -125   -83   -60     0     0     0   -36
V_ref v=.05   -27   -24   -23   -24   -23   -20   -15   -10    -6    -2    -1
MC tile v=.05   0     0   -22   -24   -24   -22   -16   -10    -6    -2     0
```

The 0s are the never-visited regions. The −36 at x = 0.6, v = 0 is the wrap-around quirk (the right-edge tiles share weights with the left edge).

**The heatmap:** a spiral. The bright centre (x ≈ −0.6 to −0.2, v ≈ 0) is the start. Each swing goes further out, and the outer arc (v ≈ 0.04–0.06, from x ≈ −0.85 to 0.5) is the final run to the goal. Near v = 0, visits only happen at x ≈ −1.2 to −0.95 and x ≈ −0.6 to −0.15.

### 3.6 Part 4 results (Sarsa)

Settings: 8 tilings × 12 × 12 per action (3456 weights), α = 0.3/8, γ = 1, ε = 0.01 + 0.19·e^(−episode/4000), 8000 episodes.

| Episode | 100 | 500 | 1000 | 2000 | 4000 | 6000 | 8000 |
|---|---|---|---|---|---|---|---|
| Avg. steps (MA 100) | 199 | 155 | 152 | 134 | 120 | 120 | 114 |

- Failed episodes (200 steps): **40%** of the first 500 → **0.2%** of the last 500.
- Greedy test (100 episodes): **100.3 ± 9.5 steps, 100%**. Compare good_policy 119.0 and naive 200.
- Video: 108 steps. A small push right → back up the left hill (t ≈ 50–70) → one big swing to the flag.

---

## Part 4. The notebook cell by cell, with the questions he could ask

### Cells 1–4: Part 1, exploring the environment

**What they do.** Cell 2 creates the environment, prints the spaces, and defines `run_episode`, the naive "always push right" policy and `plot_trajectory`. Cell 3 runs it and plots position, velocity and the phase plot. Cell 4 saves a video.

**Q: What does the printed observation space mean?** Box(low = [−1.2, −0.07], high = [0.6, 0.07]): two continuous numbers, position and velocity, with those bounds.

**Q: What does the action space mean?** Discrete(3): 0 left, 1 nothing, 2 right.

**Q: Why does the greedy strategy fail?** The engine (0.001) is weaker than gravity on the slope (up to 0.0025). Pushing right while rolling back fights the swing, so it never gains energy and rocks between −0.49 and −0.28.

**Q: How do you read the three plots?** Position over time: a sine wave that never reaches the red line at 0.5. Velocity over time: also a sine wave, tiny (±0.009). Phase plot (x vs. v): a **closed ellipse**, the same cycle forever. A working policy would make a spiral that grows outward.

**Q: Why do you need function approximation here?** The state is continuous: infinitely many states, never exactly repeated. A table can't store them or generalise between them.

### Cells 6–8: Part 2, raw and polynomial features

**What they do.** Cell 6 defines `good_policy`. Cell 7 defines normalisation, `phi_raw` and `phi_poly`, and computes the brute-force reference on a 31 × 31 grid. Cell 8 trains MC and TD with both feature sets (8000 episodes), prints the RMSEs and plots the v = 0 slice.

**Q: How are the feature vectors built?** Normalise x and v to [−1, 1]. Raw = [1, x, v]. Poly = [1, x, v, x², v², xv].

**Q: Why the constant 1?** It's the bias, so v̂ can have an offset (otherwise v̂(0, 0) = 0 always).

**Q: Why normalise?** x has a range of about 1.8, v about 0.14. Without scaling, one α would be too big for one feature and too small for the other.

**Q: Why does a linear function impose strong restrictions?** v̂ = wᵀφ can only be a weighted sum of the features: a plane for raw, a quadratic surface for poly. Learning chooses the weights, never the shape. Every weight affects every state.

**Q: Why do the results look linear or quadratic?** Because that's the only family they can come from. MC and TD just pick different members of that family.

**Q: Why don't they capture the true value?** The true value is stair-shaped with sharp jumps (one per extra swing). A global plane or parabola can't make a sharp local jump.

**Q: Why is TD raw (98) so much worse than MC raw (42)?** MC fits real returns: the best plane in the least-squares sense on the data. TD fits its own bootstrapped targets; with a bad plane those targets are wrong and the error reinforces itself (the TD fixed point ≠ the best fit). With γ = 1 nothing damps it.

**Q: And why is TD poly (42) better than MC poly (60)?** Only on the whole grid, which is 72% unvisited. On the visited states MC poly is better (12 vs. 37). MC's parabola extrapolates worse (it even predicts +27 at the goal edge).

**Q: How is the reference computed? Why is it special?** Force the simulator into each grid state and roll out the policy (20 times). That needs a small state space and the ability to set the state, which real problems don't allow.

**Q: Why are 20 rollouts unnecessary here?** The policy and the physics are deterministic, so all 20 rollouts give the same return.

### Cells 10–14: Part 3, tile coding and visitation

**What they do.** Cell 10 defines tile coding (16 tilings × 16 × 16) and trains MC and TD (10 000 episodes). Cell 11 plots one slice (v0 = 0). **Added** cell 12 plots v0 = 0 and v0 = 0.05. Cell 13 shows the visitation heatmap. **Added** cell 14 shows it on a log scale with both slices drawn on it.

**Q: Why does tile coding improve the approximation?** Local features: each small region has its own weights, so the estimate can follow steps. Overlapping shifted tilings give a fine resolution with smooth transitions. It is still linear in w, so the updates stay simple and stable.

**Q: Then why is its RMSE (47) no better than raw or poly?** It is computed over the whole grid. Never-visited tiles keep weight 0 → v̂ = 0, while the truth there is −70 to −130. On visited states the RMSE is 2.7 (MC) and 3.5 (TD), about 4× better than poly and 10× better than raw.

**Q: Why is it very accurate in some places and poor in others?** It only learns where the policy goes. Data = accuracy; no data = the initial 0.

**Q: How do the v0 = 0 and v0 = 0.05 slices relate to the heatmap?**
- v = 0 is only visited where the car turns around: the start (x ≈ −0.6 to −0.2) and the top of the left hill (x ≈ −1.2 to −0.95). Exactly there the estimate matches (e.g. −125 vs. −123). In between and on the right it is 0.
- v = 0.05 is the final run-up, visited from x ≈ −0.85 to 0.5, and matches there. To the left it is 0.

**Q: What are the ramps at the edges of the good regions?** A tile is several grid cells wide. At the edge of the visited area some of the 16 active tiles were trained and some weren't, so the estimate blends from the right value toward 0.

**Q: What does this tell you about function approximation in RL?** The approximation is only good where the data distribution puts weight. MC and TD minimise error under the on-policy distribution. In control, a changing policy can wander into unlearned regions, so exploration and coverage matter.

**Q: Why α = 0.2 / N_TILINGS?** 16 features are on, so the change in v̂(s) is about α·16·error. Dividing by 16 gives an effective step of 0.2.

**Q: More tilings or tiles: what's the trade-off?** Finer resolution, but more weights, slower updates, less generalisation and more data needed. Fewer: coarser but faster.

**Q: Why is MC ≈ TD here?** With good features the bootstrapped targets are good, so TD's bias is small.

**Q: Why −36 at x = 0.6, v = 0?** The `% 1.0` wrap: the right-edge tiles share weights with the left edge, which is about −39.

**Q: How would you read the heatmap?** A spiral outward from the start blob: each swing larger, the last arc at high positive velocity reaching the goal. Bright = many visits.

### Cells 16–18: Part 4, Sarsa control

**What they do.** Cell 16 trains Sarsa(0) with tile-coded Q (8000 episodes) and plots steps per episode plus a 100-episode moving average. Cell 17 records a video of the greedy policy. **Added** cell 18 tests the naive, good and Sarsa policies greedily on 100 episodes each.

**Q: How does this differ from Parts 2–3?**
- Prediction (Parts 2–3): fixed policy, learn V.
- Control (Part 4): learn Q(s, a), act ε-greedily on it, so the policy improves while learning. On-policy (the Sarsa target uses the action actually taken). The data changes as the policy changes.

**Q: How are the state–action features built?** Three blocks of 1152 tile features, one per action. Only the block of the chosen action is filled. So each action has its own value surface.

**Q: Why is steps per episode a good measure?** Return = −steps exactly. Lower = better, and 200 = failure.

**Q: What does the learning curve show?** The moving average drops from 199 (almost always failing) to 152 by episode 1000, 120 by 4000, and 114 by 8000. Failed episodes go from 40% to 0.2%.

**Q: Why so noisy even at the end?** Random start positions (some need an extra swing), ε-exploration and a constant α. Look at the trend.

**Q: What does the video show?** A short push right, then up the left hill, then one big swing up to the flag in 108 steps. The rocking that the greedy policy never discovered.

**Q: Is it better than the hand-made good policy?** Yes: 100.3 vs. 119.0 steps on average, both 100% success. It learned *when* to switch direction more cleverly than "push with the motion".

**Q: How does it explore with ε that small?** Optimistic initialisation: weights start at 0, every true Q is around −100, so untried actions look attractive.

**Q: Why semi-gradient?** We don't differentiate through the target's dependence on w; the target is treated as a constant.

**Q: How does ε decay?** ε = 0.01 + (0.2 − 0.01)·e^(−episode/4000): 0.2 at the start, about 0.08 at episode 4000, about 0.035 at episode 8000.

### Bigger-picture questions

**Q: How does this connect to Lab 3?** The same MC, TD and Sarsa, but the table is replaced by v̂ = wᵀφ(s). A table is the special case where φ has one 1 per state (one tile per state, one tiling).

**Q: How does it connect to Lab 5?** Lab 5 replaces the hand-made features by a neural network that learns its own features. More flexible, but less stable (no longer linear in w).

**Q: Is TD with linear function approximation guaranteed to converge?** On-policy with linear features: yes, to the TD fixed point, which can be worse than the best fit. Off-policy plus function approximation plus bootstrapping (the "deadly triad") can diverge.

**Q: What if γ < 1?** Far-away steps count less, so values are less negative and smoother. The agent still prefers fewer steps.

**Q: Why not simply use a very fine grid as a table?** Then there's no generalisation: every cell must be visited separately, so learning is very slow, and the number of cells explodes with more dimensions. Tile coding gives fine resolution *and* generalisation.

---

## Part 5. Glossary

| Term | Plain meaning | In Lab 4 |
|---|---|---|
| Continuous state | Can take any real value | (x, v) |
| Function approximation | Learn a formula instead of a table | v̂ = wᵀφ(s) |
| Feature vector φ(s) | Numbers describing a state, fed into the formula | Raw, poly, tiles |
| Weight vector w | What is learned | 3, 6, 4096 or 3456 numbers |
| Linear function approximation | v̂ is a weighted sum of features (linear in w) | All of Parts 2–4 |
| Normalisation | Rescale inputs to a common range | x, v to [−1, 1] or [0, 1] |
| Raw features | [1, x, v] | A plane |
| Polynomial features | [1, x, v, x², v², xv] | A quadratic surface |
| Tile coding / coarse coding | Several shifted grids; active tiles = 1 | 16 × 16 × 16 |
| Tiling | One grid over the state space | 16 (eval), 8 (Sarsa) |
| Generalisation | Learning in one state changes others | Local (tiles) / global (poly) |
| Reference value | Brute-force "true" V on a grid | 31 × 31, 20 rollouts |
| RMSE | Root mean squared error vs. the reference | Per method and feature set |
| On-policy distribution | How often the policy visits each state | The heatmap |
| Visitation heatmap | Histogram of visited (x, v) | Cell 13 / 14 |
| Phase plot | Position vs. velocity trajectory | Part 1 |
| MC prediction | Update toward the real return G | Parts 2–3 |
| TD(0) prediction | Update toward r + γv̂(s′) | Parts 2–3 |
| TD fixed point | Where TD converges with function approximation | Can be worse than the best fit |
| Semi-gradient | Don't differentiate the target | TD, Sarsa |
| Prediction vs. control | Evaluate a fixed policy vs. find the best one | Parts 2–3 vs. Part 4 |
| Sarsa(0) | On-policy TD control with Q | Part 4 |
| ε-greedy, decaying ε | Random with probability ε, which shrinks over time | 0.2 → 0.01 |
| Optimistic initialisation | Start values above reality to encourage trying things | w = 0 while true Q ≈ −100 |
| Moving average | Smoothed curve | 100 episodes |

---

## Part 6. Cheat sheet

### The environment
- State (x, v), x ∈ [−1.2, 0.6], v ∈ [−0.07, 0.07]. Goal at x ≥ 0.5.
- Actions: **0 left, 1 none, 2 right**. Reward −1 per step. Limit 200 steps.
- v ← v + 0.001(a − 1) − 0.0025 cos(3x); x ← x + v. The engine is weaker than gravity → you must rock.

### Formulas
- v̂(s; w) = wᵀφ(s); gradient = φ(s)
- MC: w ← w + α(G − v̂(s))φ(s)
- TD(0): w ← w + α(r + γv̂(s′) − v̂(s))φ(s)
- Sarsa: w ← w + α(r + γq̂(s′, a′) − q̂(s, a))φ(s, a)
- Tile coding: α = α₀ / #tilings

### Numbers
| | Value |
|---|---|
| Naive / good / Sarsa | 200 (0%) / 119.0 (100%) / **100.3 (100%)** steps |
| Reference range | −164 … −1 |
| RMSE raw MC / TD | 42.5 / 98.1 |
| RMSE poly MC / TD | 60.4 / 42.0 |
| RMSE tile MC / TD, whole grid | 47.3 / 47.5 |
| RMSE tile MC / TD, **visited** | **2.7 / 3.5** |
| Visited grid points | 273 / 961 (28%) |
| Sarsa moving average | 199 → 152 (1k) → 120 (4k) → 114 (8k) |
| Failed episodes | 40% → 0.2% |

### One-liners to say
- "The features fix the shape: raw gives a plane, poly a parabola. Learning only picks which one."
- "The true value is a staircase, one step per extra swing. Smooth global features can't jump."
- "Tile coding is nearly perfect where the policy goes, RMSE 2.7, and returns 0 where it never goes. Accuracy follows the data."
- "TD with bad features is worse than MC: it bootstraps on its own wrong estimates."
- "Sarsa learned the rocking trick and beats the hand-made policy: 100 vs. 119 steps."

### Traps
- Whole-grid RMSE ≠ quality where it matters. Split **visited / unvisited**.
- "Linear" = linear in **w**, not in (x, v).
- A tile value of 0 = **unknown**, not "good".
- Values are negative; closer to 0 = better.
- The reference is only possible because we can reset the simulator to any state.
