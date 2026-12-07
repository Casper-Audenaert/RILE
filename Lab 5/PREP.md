# Lab 5: Presentation prep

## 0. Explained simply

### What's in this folder

| File | What it is |
|---|---|
| `Reinforcement_Learning___Lab_5.pdf` | The handout: the tasks and questions. |
| `RL_LAB_5.ipynb` | The notebook (pre-executed): LunarLander with a random policy, then DQN, PPO and A2C from Stable-Baselines3, plus optional CartPole. |
| `SOLUTION.md` | The results per task, and why they look the way they do. |
| `PREP.md` | This file: what to say and what you might be asked. |
| `STUDY_GUIDE.md` | Everything from scratch: the environment, the three algorithms explained simply, every real number in this lab, Q&A per cell, glossary and cheat sheet. |

### The concepts in everyday words

- **LunarLander.** Land a little spaceship softly between two flags. You have a main engine (push up) and two side engines (rotate or push sideways). You get points for getting close, slow and upright, +10 per leg on the ground, +100 for coming to rest, and −100 for crashing. Firing engines costs a little fuel (points). 200 points or more = "solved".
- **Deep RL.** The same ideas as Labs 3–4 (Q-learning, actor–critic), but the table or tile coding is replaced by a **neural network** that takes the 8 numbers of the state as input.
- **DQN.** Q-learning with a neural network. Two tricks make it stable:
  - a **replay buffer**: a big memory of old moves, from which you learn in random order;
  - a **target network**: a frozen copy of the network that gives the "answer key", updated only now and then.
- **Policy gradient.** Don't learn values and then pick the best; learn the **policy itself** ("in this state, fire the main engine with probability 70%"). Actions that turned out better than expected get a higher probability.
- **Actor–critic.** Two heads: the **actor** (the policy, decides) and the **critic** (a value function, judges). The critic says "that was better or worse than I expected", which is a much less noisy signal than the raw score.
- **A2C.** The plain actor–critic: collect a few steps, update, repeat.
- **PPO.** Actor–critic with a **speed limit**: in one update, the probability of an action may not change by more than about 20%. So it can train many times on the same data without breaking the policy.
- **On-policy vs. off-policy.** DQN can learn from *old* data (off-policy, replay buffer). PPO and A2C must use *fresh* data from their current policy and throw it away after each update (on-policy).
- **Deterministic evaluation.** After training, you test with the agent's single best action, without random exploration. That's why test scores are higher than training scores.

### The whole lab in one paragraph

A random lander scores about −193 and always crashes. With 200k steps, DQN learns fastest and lands with ≈ 226–232 points. PPO learns slowly and smoothly but ends up the most consistent (≈ 226–235, 85–90% success). A2C needs 1M steps and still only reaches ≈ 160 with a huge spread. On the easy CartPole task all three become perfect (500/500), but the ranking for stability changes: there DQN is the one that collapses mid-training.

### The notebook, cell by cell

| # | Cell | What it does, in one line |
|---|---|---|
| 1–4 | Notes and setup text | Runtime and reproducibility notes, intro, "run this first". |
| 5 | Installs | `apt-get` and `pip`: swig, box2d, SB3, moviepy (Colab only). |
| 7 | Imports and helpers | Seeds everything with 42. Defines `record_video`, `show_videos`, `plot_monitor_curves` (reward, length, loss), `quick_eval`, `make_monitored_env`, a callback that saves the best model, and `train_agent` (train → evaluate on 100 episodes → print mean ± std and success rate). |
| 10 | Task 1.1: one random episode | Prints the action space Discrete(4), the 8-dimensional observation space and every step. 116 steps, return −259.7. |
| 12 | Task 1.2: random video | Five random episodes in 500 frames: all crash quickly. |
| 14 | Task 1.3: 100 random episodes | −193.03 ± 115.39, 90.1 steps, 0% success. |
| 15 | Loss explanation (text) | What the DQN, A2C and PPO losses consist of. |
| 18 | Task 2.1: train DQN | 200k steps, buffer 50k, batch 512, target sync 50, ε 1 → 0.1. Eval 232.29 ± 77.13, 83%. |
| 20 | Task 2.2: DQN plots and video | Fast rise, hovering phase (lengths ≈ 1000), small dip. Video: fast centred landing, then jitters on the pad until the 1000-step timeout. |
| 23 | Task 3.1: train PPO | 200k steps, rollouts of 8192, 40 epochs, clip 0.2. Eval 235.22 ± 52.36, 90%. |
| 25 | Task 3.2: PPO plots and video | Slow, smooth rise, then a jump to ≈ 230 at the end. Video: slow careful descent, lands at the right edge of the pad. |
| 28 | Task 4.1: train A2C | **1M** steps, n_steps 200. Eval 156.73 ± 118.09, 59%. |
| 30 | Task 4.2: A2C plots and video | Noisy plateau at 100–200, spiky loss. Video: 4 episodes, 2 bad (tilted/off-pad), 2 perfect. |
| 33 | Task 5: head-to-head | Re-evaluates all three on 100 fresh episodes: DQN 226.1 / 79%, PPO 226.4 / 85%, A2C 163.4 / 62%. |
| 36, 38, 40 | Task 6: CartPole | DQN, PPO and A2C, 150k steps each. All reach 500 ± 0. |
| 42 | Task 6: head-to-head | All three 500.00 ± 0.00, 100% success. |

## 1. Opening (30 seconds)

> "LunarLander-v3: an 8-dimensional continuous state (position, velocity, angle, angular velocity, two leg contacts), four discrete actions (nothing, left engine, main engine, right engine) and a shaped reward; 200 is 'solved'. A random policy scores −193 and always crashes. We compared three deep RL families from Stable-Baselines3: DQN (value-based, off-policy), PPO and A2C (actor–critic, on-policy). DQN learns fastest, PPO is the most stable and consistent, and A2C is the noisiest even with five times more steps."

## 2. Demo flow

| Step | Show | Say |
|---|---|---|
| 1 | Cell 14 (random stats) | "Random: −193 ± 115, 90 steps, never succeeds. It crashes within about 1.5 seconds." |
| 2 | DQN plots (cell 20) | "Passes 0 at about 65k steps and 200 at about 115k. Notice the hovering phase: episode lengths jump to 1000. It has learned not to crash but not yet to land." |
| 3 | DQN video | "Fast, centred landing, then little side-engine bursts on the pad, so it never comes to rest and times out at 1000 steps." |
| 4 | PPO plots (cell 25) | "Slowest early, but the smoothest curve; clipping prevents bad updates. It jumps to about 230 in the last rollouts. Best evaluation: 235 ± 52, 90%." |
| 5 | PPO video | "A slow, careful descent with many small corrections; lands near the right flag." |
| 6 | A2C plots (cell 30) | "1M steps and still a noisy plateau of 100–200; spiky loss. Small 200-step batches and no clipping." |
| 7 | A2C video | "Hit or miss: two landings off-pad or tilted, two perfect landings that come to rest." |
| 8 | Cell 33 (comparison) | "PPO ≈ DQN on mean return, PPO more consistent; A2C clearly behind." |
| 9 | CartPole (cells 36–42) | "All perfect at 500, but here DQN collapses mid-training and PPO is again the most stable." |

## 3. Formulas to know by heart

- DQN loss: L(θ) = E[(r + γ max_a′ Q_θ⁻(s′, a′) − Q_θ(s, a))²], with (s, a, r, s′) sampled from the replay buffer.
- Policy gradient: ∇J(θ) = E[∇ log π_θ(a|s) · A(s, a)]
- A2C advantage: A_t = r_t + γV(s_{t+1}) − V(s_t), which is the TD error.
- A2C loss: policy_loss + ent_coef · entropy_loss + vf_coef · value_loss
- PPO ratio: r_t(θ) = π_θ(a_t|s_t) / π_θold(a_t|s_t)
- PPO objective: E[min(r_t·A_t, clip(r_t, 1 − ε, 1 + ε)·A_t)], with ε = 0.2.

## 4. Numbers to remember

| | Return (eval) | Success ≥ 200 | Steps trained | Time |
|---|---|---|---|---|
| Random | −193.03 ± 115.39 | 0% | — | — |
| DQN | 232.29 ± 77.13 (Task 5: 226.10 ± 73.14) | 83% (79%) | 200k | 652 s |
| PPO | 235.22 ± 52.36 (Task 5: 226.44 ± 59.31) | 90% (85%) | 200k | 252 s |
| A2C | 156.73 ± 118.09 (Task 5: 163.36 ± 119.45) | 59% (62%) | 1M | 978 s |

- DQN passes a training mean of 0 at ≈ 65k steps and 200 at ≈ 115k; it peaks at 252 (140k), dips to 189 (170k) and ends at 239.
- PPO's training mean is only 64 at 200k, but its evaluation is 235 (stochastic training actions + the hovering phase in the last 100 episodes vs. the deterministic final policy).
- A2C plateaus at 100–190 from 300k to 1M.
- CartPole: all three 500 ± 0. PPO is at 500 from 70k steps; DQN collapses from 308 to ≈ 100 and recovers.

## 5. Likely questions and answers

### Task 1

**What does the observation contain?**
x and y position (pad at (0,0)), x and y velocity, angle, angular velocity, and two booleans for left/right leg contact. 8 numbers in total, continuous except the legs.

**What are the actions?**
0 = nothing, 1 = left orientation engine, 2 = main engine, 3 = right orientation engine. Discrete(4).

**How is the reward given?**
Shaping each step: closer to the pad, slower and more upright give more reward. +10 per leg contact, −0.3 per main-engine frame, −0.03 per side-engine frame. −100 for a crash, +100 for coming to rest. Solved = 200.

**When does an episode end?**
On a crash, when it leaves the screen (|x| ≥ 1), when it comes to rest, or after 1000 steps (truncation).

**How good is a random policy?**
−193 ± 115 over 100 episodes, about 90 steps, 0% success. It tumbles and crashes, and the −100 crash plus the shaping penalties dominate.

**Why is the spread so large (± 115)?**
Some random episodes drift slowly and crash softly (≈ −30); others spin and fly off with big shaping penalties (≈ −350).

### Task 2: DQN

**Why does DQN need experience replay?**
- Consecutive frames are almost identical, so updating on them in order gives strongly correlated gradients. The network then overfits to "what's happening right now" and forgets the rest.
- Random mini-batches from a 50k buffer are closer to independent samples (what SGD assumes), and each transition is reused many times, which makes DQN sample-efficient.

**Why a target network?**
The target r + γ max Q(s′, ·) depends on the same weights you are updating. Every update moves the target too: a moving target that can oscillate or diverge. A frozen copy θ⁻, synced every 50 steps here, keeps the target fixed for a while.

**What is the "deadly triad"?**
Function approximation + bootstrapping + off-policy learning. Together they can diverge. DQN has all three, and replay plus the target network are the patches that make it work in practice.

**How does DQN differ from the random policy?**
It learns Q(s, a) for each of the 4 actions and takes the argmax, so its actions depend on the state. Random ignores the state completely.

**Why the hovering phase (episode lengths ≈ 1000)?**
Crashing is −100. The agent first learns "firing the main engine avoids crashing", but not yet how to land and come to rest. Hovering until the 1000-step limit is a local optimum: better than crashing, worse than landing.

**What landing behaviour does DQN produce?**
A fast, direct descent to the centre of the pad. Then it keeps making small side-engine bursts and doesn't settle, so the video episode times out at 1000 steps (return 140). This fits a value-based argmax policy: when Q-values of several actions are close, the argmax switches between them, which gives jittery bang-bang control.

**Why does DQN's curve dip around 150–170k steps?**
Overestimation (max over noisy Q-values) and the shifting data distribution in the replay buffer. When the policy changes, the data changes, and Q-values for situations that are now rare can drift.

**What does ε do here?**
It goes linearly from 1.0 to 0.1 over the first 24k steps (12%), then stays at 10% random actions. That's also why training returns are lower than deterministic evaluation.

### Task 3: PPO

**How does clipping control the update size?**
- r_t = π_new / π_old for the action that was taken. The objective min(r·A, clip(r, 0.8, 1.2)·A) stops rewarding changes beyond ±20%.
- If A > 0, pushing r above 1.2 gives no extra gain; if A < 0, pushing r below 0.8 gives no extra gain. The gradient for that sample becomes 0.
- So even 40 epochs over the same batch cannot move the policy far. It is a cheap "trust region".

**Why is it more stable?**
In policy gradient, one too-big step can produce a bad policy, which then collects bad data, which makes the next update worse (collapse). Clipping prevents that first big step.

**How does PPO compare with DQN in sample efficiency?**
Early on PPO is slower: it is on-policy and must throw data away after each update, while DQN reuses every transition many times. In the end, with the same 200k steps, PPO reaches the same mean return with a smaller spread. In wall-clock time PPO was the fastest (252 s vs. 652 s).

**Why is PPO's training mean (64) so much lower than its evaluation (235)?**
- The training number averages the last 100 episodes, which still include the hovering phase.
- Training actions are *sampled* from π (exploration). Evaluation uses deterministic = True (the most likely action) of the final policy.

**What's GAE (λ = 0.98)?**
Generalised Advantage Estimation: a weighted mix of 1-step, 2-step, … advantages. λ = 0 is the pure TD error (low variance, more bias); λ = 1 is the full Monte Carlo return minus V (no bias, high variance). 0.98 is close to MC.

**Why γ = 0.999 for PPO?**
Landing takes hundreds of steps. With γ = 0.99 the +100 landing bonus 300 steps later is worth only 0.99³⁰⁰ ≈ 5%. With 0.999 it is still ≈ 74%.

**DQN vs. PPO in the videos?**
DQN: fast and direct, then jitters on the pad. PPO: slow and careful with many small corrections, lands at the edge of the pad slightly tilted. Both time out at 1000 steps in the video because they keep firing engines after touchdown.

### Task 4: A2C

**How does the critic reduce variance?**
- REINFORCE uses ∇log π · G_t. G_t sums hundreds of noisy rewards, so the variance is huge.
- A2C uses the advantage A = r + γV(s′) − V(s). Subtracting the baseline V(s) does not change the expected gradient but removes everything that is not caused by the action. Bootstrapping on V(s′) removes the noise of all later steps.

**Why is A2C worse than PPO here?**
- No clipping: one bad batch can push the policy far.
- Small batches (200 steps, one gradient step each), so the gradients are noisy.
- γ = 0.99 makes the landing bonus far away look small.
- Almost no entropy bonus (1e-5), so it may get stuck in a sub-optimal deterministic habit.

So: 5× more steps and still a 100–190 plateau.

**Why is the A2C loss so spiky?**
The value loss is a squared error on returns. A crash (−100) inside a short 200-step rollout gives a huge error, and the combined loss then jumps up to about 3400.

**A2C vs. PPO vs. DQN?**
- Stability: PPO > DQN > A2C.
- Early speed: DQN > PPO ≈ A2C (per step).
- Robustness (spread in evaluation): PPO (± 59) > DQN (± 73) > A2C (± 119).

**What does A2C's video show?**
Four episodes: two bad (tilted, or landing on the slope next to the pad), two perfect landings that come to rest quickly (208 and 248 steps). It is the only one that finishes episodes, but it is inconsistent.

**What's the difference between A2C and A3C?**
A3C runs several workers asynchronously; A2C is the synchronous version (wait for all workers, then one update). Here there is 1 environment.

### Task 5: Comparison

**Which learned fastest early?** DQN, because replay reuses data.

**Which curve is smoothest, and which oscillates?** PPO is smoothest. DQN has one dip. A2C oscillates throughout.

**Best final behaviour?** PPO: same mean as DQN but the highest success rate and the lowest spread.

**ε-greedy vs. stochastic exploration?**
- ε-greedy is uniform and undirected: 10% of the time it takes a fully random action, even an obviously terrible one.
- Stochastic policies explore in proportion to how good actions look, and the exploration fades automatically as the policy becomes confident. An entropy bonus keeps some randomness.

**How do the mechanisms explain the differences?**
- Value-based plus argmax → jittery, bang-bang control.
- Policy gradient → smooth probability changes.
- Actor–critic → lower variance than pure policy gradient.
- Off-policy replay → sample-efficient but less stable.
- On-policy → stable but data-hungry.
- PPO's clipping → the most stable.

### Task 6: CartPole

**Did all three find a good policy quickly?**
Yes, all 500 ± 0. CartPole is much simpler: 4 observations, 2 actions, +1 per step, no "land and stop" sub-goal.

**Is the ranking the same?**
- PPO is the most stable in both.
- DQN learned fastest on LunarLander, but on CartPole it collapses (308 → ≈ 100) before recovering.
- A2C, the worst on LunarLander, is fine on CartPole.

So the environment (and the tuned hyperparameters) decides which algorithm looks best.

**Why does DQN collapse on CartPole?**
Catastrophic forgetting: once it balances well, the buffer is full of "everything is fine" states. It forgets what to do near failure, starts failing again, relearns, and so on.

### General

**Why are local results different from the notebook?**
Non-deterministic BLAS/cuDNN kernels, GPU scheduling and floating-point differences add up over thousands of updates. On Colab CPU with seed 42 the results are identical.

**Why evaluate deterministically?**
To measure what has been learned, without exploration noise.

**Why are two evaluations of the same model different (232 vs. 226 for DQN)?**
`train_agent` evaluates on the training env (which continues from where training stopped); `quick_eval` makes a fresh env seeded with 42. Different start states, so slightly different scores. The spread (± 70) is much larger than that difference.

## 6. Traps to avoid

- **Don't say "PPO is off-policy".** PPO reuses a batch for several epochs, but it is still on-policy: the data comes from the policy from just before the update, and the ratio and clipping correct for that small difference.
- Actions in LunarLander: **1 = LEFT engine, 2 = MAIN, 3 = RIGHT engine** (not 1 = main).
- "Solved" = **≥ 200**, not "reaches the pad".
- The training-reward curve is **not** the final performance: it contains exploration. Quote the deterministic evaluation.
- A2C got **5× more steps** (1M vs. 200k), so it is not a fair per-step comparison, and it was still worst.
- A 1000-step episode is **not** a crash: it is a timeout (hovering, or not coming to rest on the pad).
