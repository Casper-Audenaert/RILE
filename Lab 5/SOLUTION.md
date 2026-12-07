# Lab 5: Deep RL on LunarLander — DQN vs. PPO vs. A2C (solution notes)

## What was changed in the notebook

Nothing. Lab 5 is a "read and interpret" lab: the notebook ships with pre-executed outputs (Colab CPU, seed 42), and the handout asks us to analyse the plots, numbers and videos, not to write code. Rerunning locally would give slightly different curves (see the reproducibility note in the handout), so all numbers below come from the pre-executed outputs.

I did extract the three LunarLander videos from the notebook and looked at them frame by frame; the behaviour descriptions below come from that.

## Task 1: LunarLander-v3 under a random policy

**Observation (8 numbers).**

| # | Meaning |
|---|---|
| 0, 1 | x, y position (landing pad is at (0, 0); the lander starts at the top, y ≈ 1.4) |
| 2, 3 | x, y velocity |
| 4 | body angle (radians) |
| 5 | angular velocity |
| 6, 7 | left / right leg touching the ground (1 or 0) |

Starting observation (seed 42): x = 0.002, y = 1.418, vx = 0.233, vy = 0.320, angle ≈ 0, legs 0, 0. The lander starts at the top centre with a random push.

**Actions (Discrete(4)).** 0 = do nothing, 1 = fire left orientation engine, 2 = fire main engine, 3 = fire right orientation engine.

**Reward (shaped, per step).**
- More reward for getting closer to the pad, moving slower and staying upright; less for the opposite.
- +10 for each leg that touches the ground.
- −0.3 per frame the main engine fires, −0.03 per frame a side engine fires.
- −100 on a crash, +100 when the lander comes to rest.
- An episode with return ≥ 200 counts as "solved".

**Termination.** The episode ends when the lander crashes, flies out of the screen (|x| ≥ 1), or comes to rest. It is truncated after 1000 steps.

**Random policy (100 episodes).** Average return **−193.03 ± 115.39**, average length **90.1 steps**, success rate (return ≥ 200) **0%**. The single seeded episode lasted 116 steps with return −259.7. A random lander tumbles, fires engines at random and crashes within about 1.5 seconds of game time (−100 crash penalty plus shaping penalties).

## Task 2: DQN (value-based, off-policy)

**Settings.** 200 000 steps, replay buffer 50 000, batch 512, target network synced every 50 steps, train every 4 steps, ε from 1.0 to 0.1 over the first 12% (24 000 steps), γ = 0.99, lr 6.3e-4, MLP [256, 256]. Training took 652 s.

**Learning curve.**
- Mean return (last 100 episodes): −123 at 10k steps → 0 at about 65k → **≈ 200 at 110–120k** → peak 252 at 140k.
- Then a dip to about 189 at 170k, and a recovery to 239 at 200k. The MA(50) in the plot shows the same dip around episodes 350–450.
- Episode lengths jump to the 1000-step limit around episodes 120–200 (MA ≈ 800). This is a **hovering phase**: the agent has learned not to crash but not yet how to land, so it hangs in the air until it times out. After that, lengths fall back to about 300.
- The TD loss peaks around 5 early on, when targets change fast, then settles around 0.5–1.

**Evaluation (deterministic, 100 episodes).** **232.29 ± 77.13**, 342 steps, **83%** success. In the Task 5 re-evaluation (fresh env): 226.10 ± 73.14, 79%.

**Why replay and a target network.**
- **Replay buffer.** Consecutive transitions are strongly correlated (the same descent, frame after frame). Sampling random mini-batches from 50k old transitions breaks that correlation, which SGD needs. It also reuses each transition many times, which is what makes DQN sample-efficient.
- **Target network.** The target r + γ max Q(s′, a′) would otherwise move every time θ changes: you would be chasing your own tail, and that can diverge. A frozen copy θ⁻, synced every 50 steps, keeps the target still for a while, so each update is closer to ordinary supervised regression.

**Behaviour in the video.** The DQN lander descends **fast and straight** and touches down in the centre of the pad by about frame 170. It then **keeps firing small side-engine bursts** while standing on the pad and never "comes to rest", so the video episode runs to the 1000-step limit with return 139.9: a good landing, but the engine costs eat the bonus. Some evaluation episodes show the same timeout (length 1000).

## Task 3: PPO (actor–critic, on-policy, clipped)

**Settings.** 200 000 steps (25 rollouts of 8192 steps), 40 epochs per rollout, mini-batch 1024, lr 3e-3, γ = 0.999, GAE λ = 0.98, clip ε = 0.2, entropy coefficient 0.01. Training took 252 s, the fastest of the three.

**Learning curve.**
- Mean return rises slowly and **very smoothly**: −176 at 10k, −52 at 50k, about −20 from 100k to 140k, then 0 at 160k and 64 at 200k (last-100 mean).
- In the plot, the MA(50) makes a sharp jump from about 0 to **≈ 230 in the last ~100 episodes** (episode 1000+).
- Episode lengths also show a hovering phase (episodes 850–1080, many at 1000 steps) before the agent learns to land. Then lengths settle at about 350.
- The loss falls from about 1150 to almost 0. It is dominated by the value loss, which shrinks as the critic learns the return scale.

**Evaluation (deterministic, 100 episodes).** **235.22 ± 52.36**, 382 steps, **90%** success, the best of the three. In the Task 5 re-evaluation: 226.44 ± 59.31, 85%.

**Why the training mean (64) is so much lower than the evaluation (235).** The training number is the mean of the *last 100 training episodes*: it still contains the hovering phase, and the actions in it were *sampled* from the stochastic policy. Evaluation uses the most likely action (deterministic=True) of the *final* policy.

**How clipping helps.**
- The ratio r_t = π_new(a|s) / π_old(a|s) measures how much the policy has changed for that action.
- PPO maximises min(r_t·A, clip(r_t, 0.8, 1.2)·A). Once the new policy has moved more than ±20% for an action, the gradient for that sample becomes 0.
- This makes it safe to do **40 epochs** on the same 8192-step batch without the policy jumping somewhere bad. One bad step cannot destroy the policy, and that is why PPO's curve is the smoothest.

**Behaviour in the video.** PPO descends **slowly and carefully** with many small corrections and touches down around frame 300. It lands near the **right edge of the pad, slightly tilted**, and then also keeps firing the side engine, so this video episode also hits the 1000-step limit (return 101.0). In the 100 evaluation episodes PPO is the most **consistent** (lowest std, 85–90% success).

## Task 4: A2C (actor–critic, on-policy, no clipping)

**Settings.** **1 000 000 steps** (5× the others), rollouts of n_steps = 200, lr 1e-3, γ = 0.99, GAE λ = 1.0 (plain n-step returns), entropy coefficient 1e-5 (almost none). Training took 978 s, the slowest.

**Learning curve.**
- Mean return: −178 at 10k, 0 at about 155k, about 145 at 300k.
- Then it **plateaus and oscillates between about 100 and 196** for the remaining 700k steps; it ends at 134. It never stays above 200.
- The MA(50) in the plot wanders between about 100 and 200 from episode 1200 to 3500.
- The combined loss is very spiky (up to about 3400) because the value loss jumps whenever a crash (−100) lands in a short 200-step rollout.

**Evaluation (deterministic, 100 episodes).** **156.73 ± 118.09**, 316 steps, **59%** success. In the Task 5 re-evaluation: 163.36 ± 119.45, 62%. This is the worst result and by far the largest spread.

**How the critic reduces variance.**
- The plain policy gradient uses ∇log π(a|s) · G_t. G_t is a whole noisy return, so the gradient estimate jumps around a lot.
- A2C replaces G_t by the **advantage** A_t = (r_t + γV(s_{t+1})) − V(s_t). That is "how much better was this action than what I expected here".
- Subtracting the baseline V(s) does not change the expected gradient, but it removes the part of the return that has nothing to do with the action. Bootstrapping on V(s_{t+1}) removes the noise of all later steps.
- Lower variance means more stable learning with fewer samples.

**Behaviour in the video.** The video contains **four short episodes** in 1000 frames (returns −46, 22, 239, 292).
- In the first two, A2C comes down quickly but lands **tilted or next to the pad on the slope**.
- In the last two, it lands on the pad and **comes to rest**, so the episode ends (248 and 208 steps).
- So A2C is the only agent that actually finishes episodes in its video, but it is the least reliable: hit or miss.

## Task 5: Comparison on LunarLander-v3

| | DQN | PPO | A2C |
|---|---|---|---|
| Type | Value-based (learns Q) | Actor–critic, policy gradient, clipped | Actor–critic, policy gradient |
| On/off-policy | Off-policy (replay buffer) | On-policy | On-policy |
| Exploration | ε-greedy, 1.0 → 0.1 | Sampling from π + entropy bonus 0.01 | Sampling from π, entropy ≈ 0 |
| Steps used | 200k | 200k | 1M |
| Training time | 652 s | 252 s | 978 s |
| Return ≈ 200 reached at | ≈ 110–120k steps | Only at the very end (≈ 200k) | Never (plateau 100–190) |
| Final eval (Task 5) | 226.1 ± 73.1, 79% | 226.4 ± 59.3, 85% | 163.4 ± 119.5, 62% |
| Curve | Fast rise, one dip | Slow, smooth, then a jump | Noisy, oscillating plateau |
| Video | Fast centred landing, then jitters on the pad until timeout | Slow careful descent, lands at the pad edge, keeps correcting | Fast, sometimes off-pad or tilted, sometimes perfect |

**Learning speed (early).** **DQN**. Because of replay, each transition is reused in many gradient steps, so it squeezes the most out of every sample and passes 0 after about 65k steps. PPO and A2C throw their data away after each update.

**Stability.** **PPO** has the smoothest curve, because clipping prevents destructive updates. DQN rises fast but shows a dip (overestimation, and the target moving with the replay data). A2C is the noisiest: small 200-step batches, no clipping, and bigger single updates.

**Final performance.** PPO and DQN are tied on mean return (≈ 226–235). **PPO is more consistent** (lower std, higher success rate). A2C is clearly behind despite 5× more steps.

**Exploration.**
- DQN's ε-greedy is *undirected*: with probability ε it takes a completely random action, regardless of how bad that action looks. That is crude, but it is guaranteed coverage.
- PPO and A2C explore by *sampling from their own policy*. Actions that look almost as good are tried often, and clearly bad ones rarely. The exploration shrinks automatically as the policy becomes confident.
- PPO's entropy bonus (0.01) keeps it from becoming deterministic too early. A2C's (1e-5) does almost nothing.

**Algorithmic insight.**
- **Value-based (DQN)** learns Q and acts by argmax. The argmax can flip between actions whose Q-values are close, which fits its jittery side-engine bursts on the pad.
- **Policy-gradient / actor–critic (PPO, A2C)** learns the policy directly and changes it smoothly, giving smoother control.
- **Off-policy** (DQN) can reuse old data, so it is sample-efficient but less stable. **On-policy** (PPO, A2C) must collect fresh data after every update, so it needs more samples but its updates are better behaved.
- PPO adds a **trust region** (clipping) on top of the actor–critic, which is exactly the stability difference between PPO and A2C.

## Task 6 (optional): CartPole-v1

All three reach a **perfect 500 ± 0 (100% success)** in evaluation after 150k steps.

| | DQN | PPO | A2C |
|---|---|---|---|
| Training mean (last 100) | 32 → 308 (50k) → **collapse to ≈ 100 (100k)** → 334 (150k) | 103 → 299 (40k) → **500 from 70k on** | 76 → 470 (80k) → 495–499 |
| Curve | Rise, collapse, recover | Fastest and stays at 500 | One early collapse, then stable near 500 |
| Training time | 258 s | 557 s | 258 s |

- **Did all find a good policy quickly?** Yes. CartPole is much easier: 4 observations, 2 actions, reward +1 per step, so there is no hidden "land and stop" sub-goal. All three are perfect after 150k steps, whereas on LunarLander only PPO and DQN get close to 200.
- **Is the ranking the same?** Partly.
  - **PPO is the most stable on both tasks.**
  - DQN learned fastest on LunarLander but is the *least* stable on CartPole: it collapses in the middle of training (a classic DQN effect called catastrophic forgetting). Once the replay buffer fills with only "good balancing" data, the Q-values for failure states drift.
  - A2C, worst on LunarLander, does well on CartPole.
  - So the best algorithm depends on the environment. Hyperparameters matter as much as the algorithm family.
