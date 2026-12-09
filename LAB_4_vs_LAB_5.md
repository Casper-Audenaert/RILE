# Lab 4 vs. Lab 5: what they both do, how they differ, and why

Use this file to explain both labs side by side. It goes from plain words (Part 1) to details (Parts 3–6). The numbers come from our own runs. More detail per lab is in each lab's STUDY_GUIDE.md.

---

## Part 1. The one-minute explanation

**The shared problem.** In Lab 3 (FrozenLake) the computer kept a **list** with one score per square. That only works when there are few situations. In Lab 4 and Lab 5 the situation is made of decimal numbers (positions, speeds), so there are infinitely many situations. **Both labs solve the same problem: learning when there are too many situations for a list.** The answer in both is: learn a **formula** instead of a list (function approximation).

**Lab 4 (Mountain Car): we build the formula ourselves.**
- We choose the ingredients (features): a line, a U-shape, or a mosaic of tiles. The computer only learns the weights.
- **Lesson 1:** the ingredients decide what shapes the formula can make. A line or U-shape can't follow the staircase-shaped truth; the mosaic can.
- **Lesson 2:** the formula is only accurate where the car has actually been.
- **Lesson 3:** with a good formula, Sarsa teaches the car to swing up the hill by itself (100 steps vs. 119 for our hand-made strategy).

**Lab 5 (LunarLander): a neural network builds the formula itself.**
- 8 numbers per situation: a mosaic would need far too many tiles, so a neural network finds its own ingredients.
- We compare three learning methods using a ready-made library (Stable-Baselines3):
  - **DQN** learns fastest.
  - **PPO** is the most reliable.
  - **A2C** is the shakiest.
- **Lesson:** deep RL is powerful but unstable; each method has tricks to stay stable, and the best method depends on the game.

**In one sentence:** Lab 4 shows *why* function approximation is needed and how it behaves when you control every part of it; Lab 5 scales that same idea up with neural networks and compares modern algorithms.

---

## Part 2. The ladder: Lab 3 → Lab 4 → Lab 5

| | Lab 3 | Lab 4 | Lab 5 |
|---|---|---|---|
| Game | FrozenLake (grid) | Mountain Car | LunarLander (+ CartPole) |
| Situations | 16 squares | 2 decimal numbers (x, v) | 8 decimal numbers |
| How "how good" is stored | A **table** | A **linear formula** with hand-made features | A **neural network** |
| Who makes the features? | Not needed | **We** do (raw, poly, tiles) | The **network** learns them |
| Number of knobs (weights) | 16 × 4 = 64 | 3 / 6 / 4096 / 3456 | ≈ 69 000 (DQN) / ≈ 10 000 (PPO, A2C) |
| Code | Written by hand | Written by hand | Library (Stable-Baselines3) |

Each lab adds one step of complexity. **A table is a special case of Lab 4's formula** (one tile per square, one tiling). **Lab 5's network is Lab 4's formula with learned features.**

---

## Part 3. Side-by-side facts

| | Lab 4: Mountain Car | Lab 5: LunarLander |
|---|---|---|
| Goal | Drive the car up to the flag | Land the ship softly between the flags |
| State | x ∈ [−1.2, 0.6], v ∈ [−0.07, 0.07] | x, y, vx, vy, angle, angular velocity, 2 leg contacts |
| Actions | 3: left / nothing / right | 4: nothing / left engine / main engine / right engine |
| Reward | −1 every step (no hints until the goal) | **Shaped**: hints every step (closer, slower, upright), legs +10, fuel cost, crash −100, rest +100 |
| Episode ends | Flag reached or 200 steps | Crash, off-screen, at rest, or 1000 steps |
| "Good" means | **Fewer steps** (closer to 0) | **Return ≥ 200** |
| What is learned | V(s) (Parts 2–3), then Q(s, a) (Part 4) | Q(s, a) (DQN), or policy + value (A2C, PPO) |
| Algorithms | MC and TD(0) prediction; Sarsa(0) control | DQN, A2C, PPO |
| Features | Raw, polynomial, tile coding | Neural network ([256, 256] for DQN, [64, 64] for PPO/A2C) |
| Exploration | ε-greedy, ε 0.2 → 0.01, plus optimistic start (weights 0, true values ≈ −100) | DQN: ε-greedy 1.0 → 0.1. A2C/PPO: random choice by probability + entropy bonus |
| Training | 8000–10 000 episodes, a few minutes total | 200k (DQN, PPO) or 1M (A2C) timesteps, 4–16 minutes each |
| Final result | Sarsa: **100.3 steps, 100% success** | PPO **235 (90%)**, DQN **232 (83%)**, A2C **157 (59%)** |
| Main surprise | Tile coding looks bad on the whole map (RMSE 47) but is nearly perfect where the car goes (2.7) | The landers learn to **hover** before they learn to land; DQN and PPO never fully "rest" in the videos |

---

## Part 4. The same ideas showing up in both labs

| Idea | In Lab 4 | In Lab 5 | Why it matters |
|---|---|---|---|
| **Function approximation** | v̂ = wᵀφ(s) with tiles | A neural network | Too many states for a table |
| **Generalisation** | Learning one state changes nearby tiles | Changing the network changes its output for *all* states | Saves time, but can spread errors. In Lab 5 it is the main reason for instability |
| **TD learning (bootstrapping)** | TD(0) and Sarsa: target = r + γ·(own estimate of next state) | DQN target and the A2C/PPO critic use the same idea | Fast, but learning from your own guesses can go wrong. TD raw (RMSE 98) vs. MC raw (42) shows this in Lab 4 |
| **Q-values for control** | Sarsa: Q(s, a) with tiles, press the best | DQN: Q(s, a) with a network, press the best | Same idea, bigger formula |
| **On-policy vs. off-policy** | Sarsa is **on-policy** (learns from the action it actually takes) | A2C, PPO **on-policy**; DQN **off-policy** (learns from the diary of old experiences) | Off-policy reuses data (faster) but is less stable |
| **Exploration** | ε-greedy + optimistic start | ε-greedy (DQN) vs. sampling + entropy (A2C, PPO) | You only learn about what you try |
| **"Only learns where it has been"** | Tile values stay 0 in unvisited regions (the dark parts of the heatmap) | The hovering phase: it learns "don't crash" long before it ever experiences a good landing | Data coverage decides what is learned |
| **Learning curves** | Steps per episode, should go **down** (199 → 114) | Return per episode, should go **up** (−193 → ≈ 230) | Same purpose, opposite direction; Lab 5 also plots episode length and loss |
| **Moving average** | 100-episode orange line | 50-episode orange line | Single episodes are noisy; look at the trend |
| **Test without exploration** | Greedy test: 100.3 steps | Deterministic evaluation: 232 / 235 / 157 | Test scores are better than training because nothing random happens |

---

## Part 5. The real differences, and why each lab is designed that way

### 5.1 Who decides the shape of the formula?

- **Lab 4: we do.** That is exactly what the lab is about. By swapping raw → poly → tiles you can *see* that the features fix the shape:
  - raw gives a plane (straight lines in the slice plot);
  - poly gives a quadratic surface (U-curves);
  - tiles can make any shape.
- **Lab 5: the network does.** You can't hand-design features for 8 dimensions: a tile mosaic with 10 tiles per dimension would need 10⁸ tiles per tiling. The network learns its own features.

**Why:** Lab 4 lets you understand what's happening inside; Lab 5 shows what you need when problems get bigger.

### 5.2 Stability

- **Lab 4** is linear in the weights. On-policy TD with linear features is **guaranteed to converge**, so learning is calm. The only "failure" is a formula that is too stiff (raw, poly).
- **Lab 5** uses non-linear networks. DQN has the **deadly triad** (function approximation + bootstrapping + off-policy), which can blow up. Each algorithm needs a trick:
  - DQN: replay buffer + target network.
  - A2C: a critic, to lower the noise.
  - PPO: a critic + clipping, to limit how much it can change.

**Why:** Lab 5 shows that more power brings more instability, and how modern algorithms deal with it. You can see the instability in the curves: the DQN dip, A2C's endless bouncing, PPO's smooth climb, and the DQN collapse on CartPole.

### 5.3 Prediction first, then control (Lab 4) vs. control only (Lab 5)

- **Lab 4** first does **prediction** (Parts 2–3): evaluate a *fixed* strategy and compare it with a known answer key (the reference V). Only because we know the true answer can we measure RMSE and *see* where the formula is wrong.
- **Lab 5** goes straight to **control**: find the best strategy. There is no answer key, so we judge by score, success rate and videos.

**Why:** you first need to understand how well a formula can *represent* values (Lab 4) before you trust it to *find* a strategy (Lab 5).

### 5.4 Value-based only (Lab 4) vs. value-based and policy-based (Lab 5)

- **Lab 4**: everything is about values (V, then Q). The strategy is "press the button with the highest Q".
- **Lab 5** adds **policy-based** methods (A2C, PPO). The network directly outputs button probabilities, and a critic judges.

**Why:** policy-based methods give smoother behaviour and also work for continuous actions (like "how hard to push"), where "pick the highest Q" is impossible.

### 5.5 Reward design

- **Mountain Car:** −1 every step, no hints. The agent only finds out it did well when it happens to reach the flag. That's why the optimistic start (weights 0, true values ≈ −100) is so important for exploration.
- **LunarLander:** a **shaped** reward with hints every step (closer, slower, upright = good). Learning gets direction early, but the agent can also get stuck in a "good enough" habit: hovering, or fidgeting on the pad instead of resting.

### 5.6 Hand-written vs. library

- **Lab 4:** every update rule is written out (w ← w + α·error·φ), so you see the maths.
- **Lab 5:** Stable-Baselines3. You set the hyperparameters (learning rate, γ, batch size, clipping) and compare behaviour.

**Why:** Lab 4 is about understanding the mechanism; Lab 5 is about how real RL is done in practice and how to compare algorithms.

---

## Part 6. Results next to each other

**Lab 4**

| Strategy | Steps | Success |
|---|---|---|
| Always push right | 200 | 0% |
| Push with your motion (hand-made) | 119.0 ± 3.5 | 100% |
| **Sarsa with tile coding (learned)** | **100.3 ± 9.5** | **100%** |

| Formula (RMSE in steps) | MC | TD |
|---|---|---|
| Raw, whole map | 42.5 | 98.1 |
| Poly, whole map | 60.4 | 42.0 |
| Tiles, whole map | 47.3 | 47.5 |
| **Tiles, only where the car drives** | **2.7** | **3.5** |

**Lab 5**

| Agent | Test return | Good landings | Training |
|---|---|---|---|
| Random | −193 ± 115 | 0% | — |
| DQN | 232 ± 77 | 83% | 200k steps, 652 s |
| **PPO** | **235 ± 52** | **90%** | 200k steps, 252 s |
| A2C | 157 ± 118 | 59% | 1M steps, 978 s |
| CartPole, all three | 500 ± 0 | 100% | 150k steps |

**What both tables show:** learning beats both the dumb baseline and (in Lab 4) even our own hand-made strategy. Lab 4's spread is small (± 9.5 steps): an easy, calm problem. Lab 5's spread is large (± 50–120): a harder, noisier problem.

---

## Part 7. How to explain both labs (a script you can say)

> "Both labs deal with the same problem: the states are continuous, so you can't keep a table like in Lab 3. You learn a formula instead.
>
> In **Lab 4** we build that formula ourselves with Mountain Car. First we show that pushing straight at the goal fails, because you have to swing. Then we estimate the value of a fixed strategy with three feature sets. A plane and a parabola are too stiff: the true value is a staircase, one step per extra swing. Tile coding can follow it: an error of only about 3 steps where the car drives, but it stays 0 where the car never goes, because you only learn where you have data. Finally Sarsa with tile coding learns to drive by itself and needs about 100 steps, better than our hand-made strategy at 119.
>
> In **Lab 5** the problem is bigger, 8 numbers, so a neural network learns the features. We compare three algorithms on LunarLander:
> - **DQN** is Q-learning with a network, a replay buffer and a target network. It learns fastest.
> - **A2C** is an actor–critic. The critic says whether an action was better than expected, but its updates are small and noisy, so it's the shakiest: 157 points even after 1M steps.
> - **PPO** is actor–critic with clipping, so the policy can't change more than 20% per update. Slower at first, but the most reliable: 235 points, 90% good landings.
>
> On CartPole all three are perfect, but there DQN was the unstable one, so the best method depends on the problem."

---

## Part 8. Questions that compare the two labs

**Q: What do Lab 4 and Lab 5 have in common?**
Both replace a table with a function approximator because the state is continuous. Both use TD-style learning (bootstrapping), ε-greedy exploration, Q-values for control, learning curves, and a final test without exploration.

**Q: What's the biggest difference?**
Lab 4: linear formula with features **we** design (tile coding). Lab 5: a neural network that learns its own features. More power, but less stable, so it needs extra tricks.

**Q: Why not use tile coding in Lab 5?**
It explodes in high dimensions: 8 dimensions × 10 tiles each = 10⁸ tiles per tiling. A network handles many inputs easily.

**Q: Why not use a neural network in Lab 4?**
You could, but Lab 4 wants you to *see* how features shape the result and to compare with a known true value. With a linear formula you can understand exactly what is happening, and it is guaranteed to converge.

**Q: Which algorithm in Lab 5 is closest to Lab 4's Sarsa?**
DQN: both learn Q(s, a) with TD and press the best button. The differences: DQN uses a network instead of tiles, Q-learning's max instead of Sarsa's next action (off-policy vs. on-policy), and a replay buffer + target network.

**Q: Where does Lab 4's prediction part show up in Lab 5?**
In the **critic** of A2C and PPO. It learns V(s) with TD, exactly like Lab 4's Part 2–3, but with a network.

**Q: Lab 4 showed that a formula is only accurate where you have data. Where do you see that in Lab 5?**
In the hovering phase: the lander first learns "don't crash" (it has lots of crash data), but it can only learn to land once it has actually experienced landings. And A2C's poor result partly comes from noisy, too little data per update.

**Q: Why is the Lab 4 curve going down and the Lab 5 curve going up, if both are good?**
Lab 4 plots **steps** (fewer = better, since every step costs −1). Lab 5 plots **return** (more = better).

**Q: Which lab's problem is harder, and how can you tell?**
Lab 5. More state numbers, more actions, a more complex reward, much longer training, and a far bigger spread in results (± 50–120 vs. ± 9.5).

**Q: What is the deadly triad, and which lab has it?**
Function approximation + bootstrapping + off-policy learning can make learning blow up. Lab 4's Sarsa is on-policy and linear, so it is safe. Lab 5's DQN has all three, which is why it needs a replay buffer and a target network.

**Q: In both labs, why is the test better than training?**
Training includes exploration (random actions). The test always takes the best action: Lab 4 greedy test, Lab 5 `deterministic=True`.

---

## Part 9. One-line summaries

- **Lab 3:** a table works when there are few states.
- **Lab 4:** with continuous states, learn a formula; the features decide what it can learn, and it is only accurate where you have data.
- **Lab 5:** a neural network learns the features itself; DQN is fastest, PPO is most reliable, A2C is shakiest, and the best choice depends on the problem.
