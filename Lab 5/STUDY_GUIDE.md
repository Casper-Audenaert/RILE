# Lab 5 study guide: Deep RL on LunarLander from start to finish

Read it top to bottom once. After that, Part 6 (the cheat sheet) is enough for a quick refresh. **New to RL or short on time? Start with Part 0.** It explains everything in plain words with the real numbers from our run.

0. The simple version: the concepts, how each algorithm works, what every output means
1. Reward, return and value in LunarLander (and CartPole)
2. The three algorithms explained simply: DQN, A2C, PPO
3. What each value is in this lab (the real numbers)
4. The notebook cell by cell, with the questions he could ask
5. Glossary
6. Cheat sheet

---

## Part 0. The simple version (start here)

### 0.1 The big idea in one paragraph

A small spaceship has to land softly between two flags. The situation is described by **8 numbers** (position, speed, tilt, legs touching…), so there are far too many situations for a list, and making a tile mosaic for 8 dimensions would need far too many tiles. So we let a **neural network** learn the formula by itself. This is **deep RL**. The lab compares three ways of learning with a network (DQN, A2C, PPO) and asks: which learns fastest, which is steadiest, and which lands best?

### 0.2 The concepts in plain words

| Concept | Plain meaning | In this lab |
|---|---|---|
| State / observation | The 8 numbers the pilot sees | x, y, speed x, speed y, angle, turning speed, left leg down?, right leg down? |
| Action | 4 buttons | 0 nothing, 1 left engine, **2 main engine**, 3 right engine |
| Reward | Points for each step | Closer, slower and upright = plus; each leg on the ground +10; fuel costs a little; crash −100; coming to rest +100 |
| Return | Total points in one attempt | **≥ 200 = a good landing ("solved")**. Random ≈ −193 |
| Episode | One attempt | Ends at a crash, flying off-screen, coming to rest, or after 1000 steps |
| Neural network | A flexible formula with thousands of knobs that finds its own patterns | Replaces Lab 4's tile coding |
| Q-value | "How many points if I press this button now?" | What DQN learns |
| Policy | "With what chance do I press each button?" | What A2C and PPO learn, e.g. main engine 80% |
| Actor | The part that decides (the policy) | A2C, PPO |
| Critic | The part that judges ("was that better than expected?") | A2C, PPO |
| Advantage | Points you got minus points the critic expected | Positive → do it more often; negative → less |
| Replay buffer | A diary of old experiences, re-read in random order | DQN, 50 000 memories |
| Target network | A frozen copy of the network used to make the "correct answers" | DQN, refreshed every 50 steps |
| Clipping | A speed limit: the policy may change at most 20% per update | PPO |
| Off-policy | May learn from old experiences | DQN |
| On-policy | Only learns from fresh experiences, then throws them away | A2C, PPO |
| Exploration | Trying things you're not sure about | DQN: random button 10% of the time. A2C/PPO: pick buttons by their chances |
| Deterministic test | After training: always press the best button, no randomness | All test scores in this lab |
| Timestep | One frame of the game | DQN and PPO trained 200 000, A2C 1 000 000 |

### 0.3 How each part works, step by step

**Task 1: random pilot (the baseline).**
1. Press random buttons.
2. **Result:** crashes every time, after about 90 steps, with **−193** points on average. 0% good landings.
3. **Why it's there:** it is the "zero point". Any learning should beat this.

**Task 2: DQN, "the scorekeeper".**
1. The network looks at the 8 numbers and gives a score to each of the 4 buttons.
2. Press the highest-scoring button (or, at first, often a random one; randomness drops from 100% to 10%).
3. Write every experience in the diary (replay buffer).
4. Every 4 steps, take 512 random pages from the diary and adjust the scores toward "reward + best score of the next situation".
5. The "correct answers" come from a frozen copy of the network, refreshed every 50 steps, so the target doesn't move while you aim.
6. **Result:** learns **fastest**; test score **232** (83% good landings).

**Task 3: PPO, "the player with a careful coach".**
1. The network gives a **chance** for each button, and a second head (the critic) guesses how many points to expect.
2. Play 8192 steps with those chances.
3. For each step, compute the advantage: better or worse than the critic expected?
4. Go over those 8192 steps **40 times**, making good actions more likely and bad ones less likely, **but never more than 20% change** (clipping).
5. Throw the data away and play again.
6. **Result:** slow start, then the **steadiest**; test score **235** (90%), the smallest spread.

**Task 4: A2C, "the player with a coach" (no speed limit).**
1. Same actor and critic idea as PPO.
2. Play only 200 steps, do **one** update, throw the data away, repeat.
3. No speed limit, small batches, so each update is noisy.
4. **Result:** the **shakiest**, even with 5× more practice (1 million steps); test score **157** (59%).

**Task 5: head-to-head.** All three tested again on 100 new attempts: DQN 226 (79%), PPO 226 (85%), A2C 163 (62%). Same picture.

**Task 6: CartPole (balance a stick on a cart).** An easy game: 4 numbers, 2 buttons, +1 per step, max 500. All three get a perfect **500**. But during training DQN was the shaky one here. **The "best" method depends on the game.**

### 0.4 What every output means, with our numbers

| Output | What you see | What it means |
|---|---|---|
| Step-by-step printout (Task 1) | Each step: the 8 numbers, the action, the reward | You can read the situation: e.g. y = 1.4 means high up; legs = 0 0 means not touching the ground |
| Random statistics | −193.03 ± 115.39, 90.1 steps, 0% | Average score, how much it varies (±), how long attempts last, how often it lands well |
| Random video | The lander tumbles and crashes 5 times | The baseline: no skill at all |
| Progress prints during training | Every 10 000 steps: the average of the last 100 attempts | A live score of how training is going. Includes the random exploring, so it is lower than the test |
| Evaluation print after training | e.g. DQN 232.29 ± 77.13, 342 steps, 83% | Average test score; the ± is how **consistent** it is (smaller = more reliable); % = good landings |
| **Plot 1: reward per episode** | Blue dots = each attempt, orange line = average | Going **up** = learning. Above 200 = good landings. Big up-and-down = unstable |
| **Plot 2: length per episode** | Number of steps per attempt | **Short (≈ 100)** = crashing fast. **Very long (1000)** = **hovering**: it learned "don't crash" but not "land". **Medium (≈ 200–400)** = proper landings |
| **Plot 3: loss** | How wrong the network's guesses are | Roughly going down = the guesses improve. Spikes are normal (a sudden crash surprises it). A2C's spikes go up to ≈ 3400: very noisy learning |
| DQN curves | Fast rise: around 0 at 65k steps, above 200 at 115k; a hovering phase; a dip; ends ≈ 239 | Fast learner, but with wobbles |
| PPO curves | Slow, smooth climb; hovering phase; jumps to ≈ 230 at the very end | Slow but steady |
| A2C curves | Climbs to ≈ 150 by 300k, then bounces between 100 and 200 for 700k steps | Never settles: unstable |
| DQN video | Fast, straight to the centre of the pad, then keeps fidgeting with the side engines until the 1000-step limit (140 points) | It lands, but never "rests", so it misses the +100 bonus |
| PPO video | Slow, careful descent, lands at the edge of the pad, keeps correcting (101 points, time limit) | Careful style, also never fully rests |
| A2C video | 4 attempts: −46, 22, 239, 292 | Hit or miss: two bad landings, two perfect ones |
| Task 5 table | DQN 226 ± 73 (79%), PPO 226 ± 59 (85%), A2C 163 ± 119 (62%) | DQN and PPO are equally good on average; PPO is more consistent (smaller ±) |
| CartPole table | All three 500 ± 0, 100% | Easy game: everyone is perfect at the end. Differences only show **during** training |

**Why is the test score higher than the training curve?** During training the agent deliberately does random things to explore (DQN 10% random buttons, PPO/A2C pick buttons by chance). In the test it always presses its best button.

### 0.5 The story in five sentences

1. The spaceship has too many situations for a list or a mosaic, so a neural network learns the formula.
2. DQN scores every button and keeps a diary of old experiences: it learns fastest.
3. A2C has a player and a coach, but its updates are small and noisy: it is the shakiest.
4. PPO is A2C with a speed limit on change: slower to start, but the most reliable.
5. On an easy game (CartPole) all three are perfect, so which method is best depends on the problem.

---

## Part 1. Reward, return and value in LunarLander

### 1.1 The game

A small spaceship starts at the top of the screen with a random push. It must land softly on the pad between the two flags, at (0, 0). Gravity pulls it down. It has three engines:

| Action | What it does |
|---|---|
| 0 | Nothing (fall) |
| 1 | Fire the **left** orientation engine (rotates / pushes the lander) |
| 2 | Fire the **main** engine (pushes up, against gravity) |
| 3 | Fire the **right** orientation engine |

| RL word | LunarLander |
|---|---|
| Agent | The pilot (the neural network) |
| State | 8 numbers: x, y, vx, vy, angle, angular velocity, left leg contact, right leg contact |
| Action | One of the 4 above (Discrete(4)) |
| Environment | `gymnasium` LunarLander-v3 (Box2D physics) |
| End of the game | Crash, flying off-screen (\|x\| ≥ 1), coming to rest, or 1000 steps |

The state is **continuous**: no table can hold every state. That's why we need function approximation, here a neural network (Lab 4 used tile coding).

### 1.2 Reward: the score for one step

LunarLander has a **shaped** reward: you get feedback at every step, not only at the end.

- Moving **closer** to the pad, **slower**, and staying **upright** → positive. The opposite → negative.
- **+10** for each leg that touches the ground.
- **−0.3** per frame with the main engine on, **−0.03** per frame with a side engine on (fuel cost).
- **−100** for a crash, **+100** for coming to rest.

**Tiny example:** a good landing collects roughly +100 (rest) + 20 (two legs) + the shaping for approaching the pad, minus fuel. That's how a good episode ends up at 200–300.

### 1.3 Return: the total score of one game

The return is the sum of all rewards in an episode. **≥ 200 = solved.**

- Random pilot: about **−193** (always crashes).
- Good pilot: **230–290**.
- Pilot that lands but keeps firing engines until the 1000-step limit: about **100–140** (it never gets the +100 rest bonus, and fuel costs keep adding up).

### 1.4 Value and Q-value

- **V(s)**: the expected return from state s (used by the critic in A2C/PPO).
- **Q(s, a)**: the expected return if you press a in s and then continue (used by DQN).
- **γ (gamma)**: how much later rewards count. DQN and A2C use 0.99; PPO uses 0.999. Landing takes hundreds of steps: with 0.99 the +100 rest bonus 300 steps away counts only 0.99³⁰⁰ ≈ 5%; with 0.999 it counts ≈ 74%.

### 1.5 CartPole (optional Task 6)

Balance a pole on a cart. 4 observations (cart position, cart velocity, pole angle, pole angular velocity), 2 actions (push left / push right), **+1 per step** the pole stays up. The episode ends if the pole tilts beyond about 12° or the cart leaves the track, and it is capped at **500** steps. So the maximum return is 500.

---

## Part 2. The three algorithms explained simply

### 2.1 From Lab 3 and 4 to deep RL

| Lab | How we store "how good" | Example |
|---|---|---|
| 3 | A table: one number per square | Q-learning on FrozenLake |
| 4 | Linear: w·φ(s), with hand-made features (tile coding) | Sarsa on Mountain Car |
| 5 | A **neural network**: the 8 numbers in, Q-values or action probabilities out | DQN, A2C, PPO |

The network finds its own features, but it brings new instability: changing the weights for one state changes the output for *all* states.

### 2.2 DQN: Q-learning with a neural network (value-based, off-policy)

DQN is Q-learning from Lab 3 with a network instead of a table:

> Q(s,a) ← toward r + γ · max_a′ Q(s′, a′)

becomes: minimise (r + γ · max_a′ Q_θ⁻(s′, a′) − Q_θ(s, a))².

With a network, plain Q-learning becomes unstable. Two tricks fix that:

1. **Replay buffer.** Store every (s, a, r, s′, done) in a big memory (50 000 here). Learn from **random batches** of 512. Consecutive frames are almost identical; learning on them in order is like studying one page 100 times in a row. Random batches mix everything, and every memory is reused many times (sample-efficient).
2. **Target network θ⁻.** A frozen copy of the network that computes the target. It is updated every 50 steps. Without it, every update also moves the target: like trying to hit a target that moves every time you shoot.

**Exploration: ε-greedy.** With probability ε take a random action, otherwise the best one. Here ε goes from 1.0 (fully random) to 0.1 over the first 24k steps.

**Acting:** take argmax_a Q(s, a).

**Off-policy:** it can learn from old data in the buffer, collected by older versions of itself, just like offline Q-learning in Lab 3 Task 4.

### 2.3 Policy gradient: learn the policy directly

Instead of learning values and picking the best, the network outputs **probabilities**: π(a|s) = [nothing 10%, left 5%, main 80%, right 5%]. Learning rule:

> Make actions that turned out **better than expected** more likely, and worse ones less likely.

Formula: increase log π(a|s) in proportion to how good the action was. If you measure "how good" with the whole return G, the estimate is **very noisy**: one episode's return depends on hundreds of later random events.

### 2.4 A2C: actor–critic (on-policy)

Two parts, usually sharing one network:
- **Actor** = the policy π(a|s): decides.
- **Critic** = the value function V(s): judges.

Instead of the noisy return, the actor uses the **advantage**:

> A = r + γ·V(s′) − V(s) = "how much better was this step than the critic expected?"

**Tiny example:** the critic expected V(s) = 50. You fired the main engine, got r = 2 and landed in s′ with V(s′) = 55. A = 2 + 0.99·55 − 50 ≈ 6.5 > 0, so "main engine here" becomes a bit more likely.

Why that helps: subtracting V(s) removes the part of the score that was "already expected in this state", and using V(s′) instead of the rest of the episode removes the noise of everything afterwards. **Lower variance → more stable learning.**

A2C loop: run 200 steps (n_steps) → compute advantages → one gradient update → **throw the data away** (on-policy) → repeat.

Loss = policy_loss + ent_coef · entropy_loss + vf_coef · value_loss
- **policy_loss**: −log π(a|s)·A (make good actions likely).
- **value_loss**: (V(s) − target)² (train the critic).
- **entropy_loss**: −entropy (a bonus for staying a bit random; exploration).

### 2.5 PPO: actor–critic with a speed limit (on-policy)

PPO = A2C + one idea: **don't change the policy too much in one update.**

The ratio r = π_new(a|s) / π_old(a|s) says how much the probability of the taken action has changed. PPO uses

> min( r·A , clip(r, 0.8, 1.2)·A )

So once the probability has gone up (or down) by more than 20%, there is **no more reward for pushing further**. The gradient for that sample becomes 0.

**Tiny example:** A = +5. The old policy gave "main engine" 50%. If the new policy gives 55% (r = 1.1), the objective is 5.5 and it keeps improving. At 70% (r = 1.4) it is clipped at 1.2·5 = 6, so there is no further push.

Why that helps: with this safety rail, PPO can train **40 epochs** on the same 8192 steps of data (more learning per sample than A2C) without a single bad step wrecking the policy.

### 2.6 On-policy vs. off-policy (again)

| | Uses which data? | Consequence |
|---|---|---|
| DQN (off-policy) | Anything in the replay buffer, even from old policies | Reuses data: sample-efficient, but less stable |
| A2C, PPO (on-policy) | Only data from the current policy; thrown away after the update | Needs more samples, but updates are cleaner |

### 2.7 Exploration

- **DQN, ε-greedy.** 10% of the time a *completely* random action, even a terrible one. Undirected.
- **A2C/PPO, stochastic policy.** Actions are *sampled* from π, so near-best actions are tried often and bad ones rarely. As π becomes confident, exploration fades automatically. The **entropy bonus** (PPO 0.01, A2C 1e-5) keeps some randomness.

### 2.8 Deterministic evaluation

After training: no ε, no sampling. Just take the best action (DQN: argmax Q; PPO/A2C: the most likely action). That's why evaluation scores are higher than the training curve.

---

## Part 3. What each value is in this lab

### 3.1 Random policy (Task 1)

| | Value |
|---|---|
| Single episode (seed 42) | 116 steps, return −259.7 |
| 100 episodes | **−193.03 ± 115.39** |
| Average length | **90.1 steps** |
| Success (≥ 200) | **0%** |
| First 10 returns | −351, −187, −354, −335, −205, −29, −76, −95, −49, −359 |

Starting observation: [0.002, 1.418, 0.233, 0.320, −0.003, −0.053, 0, 0] → top centre, drifting right and up.

### 3.2 Hyperparameters

| | DQN | PPO | A2C |
|---|---|---|---|
| Steps | 200k | 200k | **1M** |
| Learning rate | 6.3e-4 | 3e-3 | 1e-3 |
| γ | 0.99 | 0.999 | 0.99 |
| Data per update | batch 512 from buffer 50k, every 4 steps | rollout 8192 steps, 40 epochs, mini-batch 1024 | rollout 200 steps, 1 update |
| Special | target sync every 50 steps; ε 1.0 → 0.1 over 12% | clip 0.2, GAE λ 0.98, entropy 0.01 | GAE λ 1.0, entropy 1e-5 |
| Network | MLP [256, 256] | SB3 default MLP [64, 64] | SB3 default MLP [64, 64] |
| Training time | 652 s | 252 s | 978 s |

### 3.3 Learning curves: training mean return (last 100 episodes)

| Steps | 10k | 50k | 100k | 120k | 140k | 170k | 200k | 300k | 600k | 1M |
|---|---|---|---|---|---|---|---|---|---|---|
| DQN | −123 | −52 | 162 | 208 | **252** | 189 | 239 | | | |
| PPO | −176 | −52 | −16 | −20 | −16 | 12 | 64 | | | |
| A2C | −178 | −121 | −58 | −56 | −30 | 17 | 21 | 145 | 189 | 134 |

What you see in the plots:
- **DQN.** Steep rise. Episode lengths jump to ≈ 800 on average around episodes 120–200 (the **hovering phase**: it has learned not to crash but not yet to land). Then lengths drop to ≈ 300. A visible dip around episodes 350–450. TD loss ≈ 5 early, then 0.5–1.
- **PPO.** A slow, smooth climb, a hovering phase at episodes 850–1080, then the MA(50) jumps to **≈ 230** at the very end. Loss falls from ≈ 1150 to ≈ 0.
- **A2C.** Climbs to ≈ 150 by 300k, then a noisy plateau of 100–200 for 700k steps. Very spiky loss (up to ≈ 3400).

### 3.4 Evaluation (deterministic, 100 episodes)

| | Right after training | Task 5 re-evaluation (fresh env) |
|---|---|---|
| DQN | 232.29 ± 77.13, 342 steps, **83%** | 226.10 ± 73.14, 400 steps, **79%** |
| PPO | **235.22 ± 52.36**, 382 steps, **90%** | **226.44 ± 59.31**, 404 steps, **85%** |
| A2C | 156.73 ± 118.09, 316 steps, 59% | 163.36 ± 119.45, 293 steps, 62% |

### 3.5 The videos (same start, seed 42)

| | Frames | What happens |
|---|---|---|
| Random | 500 (5 episodes) | Tumbles and crashes every time; returns −351, −131, −208, −29, −165 |
| DQN | 1000 (1 episode, **timeout**, return 139.9) | Fast, straight descent to the centre of the pad by frame ≈ 170. Then it stands on the pad making small side-engine bursts and never comes to rest |
| PPO | 1000 (1 episode, **timeout**, return 101.0) | Slow, careful descent with many small corrections; lands at frame ≈ 300 at the right edge of the pad, slightly tilted, and keeps firing the side engine |
| A2C | 1000 (4 episodes: −46, 22, 239, 292) | Fast descents. Two bad landings (tilted / on the slope next to the pad), two perfect ones that come to rest (208 and 248 steps) |

### 3.6 CartPole (Task 6)

| | DQN | PPO | A2C |
|---|---|---|---|
| Training mean at 10k / 50k / 100k / 150k | 32 / 308 / **100** / 334 | 103 / 388 / **500** / 500 | 76 / 198 / 472 / 496 |
| Evaluation | 500 ± 0, 100% | 500 ± 0, 100% | 500 ± 0, 100% |
| Training time | 258 s | 557 s | 258 s |

PPO is at 500 from 70k steps and stays there. DQN collapses mid-training (308 → ≈ 100) and recovers. A2C has one early collapse (episodes ≈ 230–420), then stays near 500.

---

## Part 4. The notebook cell by cell, with the questions he could ask

### Cells 1–7: notes, setup and helpers

**What they do.** Runtime and reproducibility notes; install Box2D, SB3 and moviepy; import everything; seed 42. The helpers:
- `record_video`: plays a model (or random) and saves an mp4.
- `plot_monitor_curves`: three plots: episode reward, episode length, training loss (for A2C the loss is rebuilt as policy + ent_coef·entropy + vf_coef·value).
- `quick_eval`: 100 deterministic episodes → mean, std, length, success rate.
- `make_monitored_env`: wraps the env in `Monitor`, which logs every episode's return and length to a csv.
- `SaveOnBestTrainingRewardCallback`: every 10k steps, prints the mean of the last 100 episodes and saves the best model.
- `train_agent`: builds the model → trains → evaluates 100 episodes → prints the results.

**Q: Why fix a seed?** For reproducibility: the same seed gives the same random numbers, and on Colab CPU identical results.

**Q: Why might your own results differ?** GPU/BLAS kernels are not fully deterministic, and small floating-point differences add up over thousands of updates.

**Q: What does `Monitor` do?** It records the return and length of every training episode; those are the curves in the plots.

### Cells 10–14: Task 1, the random policy

**What they do.** Cell 10: one random episode, printing every step (116 steps, −259.7). Cell 12: a video of 500 random frames. Cell 14: 100 random episodes → −193.03 ± 115.39, 90.1 steps, 0%.

**Q: What does each observation component mean?** x, y position relative to the pad; x, y velocity; angle; angular velocity; left and right leg contact (0/1).

**Q: What are the actions?** 0 nothing, 1 left engine, 2 main engine, 3 right engine.

**Q: How are rewards given?** Shaped every step (closer/slower/upright = good), +10 per leg contact, fuel costs (main −0.3, side −0.03 per frame), −100 crash, +100 at rest.

**Q: When does an episode end?** Crash, off-screen, at rest, or after 1000 steps.

**Q: How good is random?** Terrible: −193 on average, always crashes within about 90 steps, 0% success.

**Q: Why is random so short (90 steps) while good agents take 300+?** Random crashes quickly. Good agents descend slowly and carefully.

### Cell 15: the loss functions (text)

**Q: What is DQN's loss?** The squared TD error: (r + γ max Q_target(s′, ·) − Q(s, a))². There is only a value loss.

**Q: What are A2C's and PPO's losses?** policy_loss + ent_coef·entropy_loss + vf_coef·value_loss. PPO's policy loss is the clipped version.

**Q: What does a decreasing value loss mean?** The critic predicts returns better.

**Q: Why doesn't the policy loss mean much by itself?** Its size depends on the advantages, which are re-centred every batch. Only its gradient direction matters.

### Cells 18–20: Task 2, DQN

**What they do.** Cell 18 trains DQN for 200k steps and evaluates it (232.29 ± 77.13, 83%). Cell 20 plots the curves and records the video.

**Q: Why does DQN need a replay buffer?** Consecutive frames are correlated, and SGD assumes independent samples. Random batches break the correlation and let each transition be reused many times.

**Q: Why a target network?** Otherwise the target moves with every update (chasing your own tail) and training can oscillate or diverge. The frozen copy is synced every 50 steps.

**Q: What's the "deadly triad"?** Function approximation + bootstrapping + off-policy. Together they can diverge; DQN has all three, and replay plus the target network keep it under control.

**Q: How does it differ from the random policy?** It learns Q(s, a) and takes the best action for the current state, instead of ignoring the state.

**Q: What does the plot show?** A fast rise (0 at ≈ 65k steps, 200 at ≈ 115k), a hovering phase with episode lengths up to 1000, a dip at ≈ 170k, and an end around 239.

**Q: What is the hovering phase?** The agent learned "main engine = don't crash" before learning "how to land and stop". It hovers until the 1000-step limit: a local optimum.

**Q: What landing does DQN produce?** Fast and centred, then jittery: small side-engine bursts on the pad, never at rest, so the video times out (return 140). This is typical bang-bang control from an argmax over close Q-values.

**Q: Why is training reward lower than evaluation?** During training 10% of actions are random (ε = 0.1).

### Cells 23–25: Task 3, PPO

**What they do.** Cell 23 trains PPO for 200k steps (235.22 ± 52.36, 90%). Cell 25 plots and records the video.

**Q: How does PPO's clipping work?** The ratio π_new/π_old is clipped to [0.8, 1.2], so there is no gain from changing an action's probability by more than 20% in one update. This allows 40 epochs on the same data without destroying the policy.

**Q: Why is that more stable?** A too-large policy step gives a bad policy → bad data → worse updates (collapse). Clipping blocks the first big step.

**Q: PPO vs. DQN sample efficiency?** PPO is slower early (it throws data away after each update; DQN reuses it). At 200k steps both are at about the same mean return, with PPO more consistent. PPO was much faster in wall-clock time (252 s vs. 652 s).

**Q: Why does the training mean say 64 but the evaluation 235?** The last 100 training episodes still include the hovering phase, and training actions are sampled. Evaluation uses the deterministic final policy.

**Q: What are n_steps, n_epochs and batch_size?** Collect 8192 steps → go 40 times over them in mini-batches of 1024 → collect again. 200k / 8192 ≈ 25 rollouts.

**Q: What are GAE and λ?** A way to compute advantages that mixes short (TD) and long (MC) estimates. λ = 0.98 is close to MC: little bias, a bit more variance.

**Q: PPO vs. DQN in the videos?** PPO is slower and more careful with continuous small corrections, landing at the edge of the pad. DQN is faster and more direct to the centre, then jittery.

### Cells 28–30: Task 4, A2C

**What they do.** Cell 28 trains A2C for 1M steps (156.73 ± 118.09, 59%). Cell 30 plots and records the video.

**Q: How does the critic reduce variance?** It replaces the whole noisy return by the advantage r + γV(s′) − V(s). The baseline V(s) removes what was already expected; V(s′) replaces the noisy rest of the episode.

**Q: Why is A2C worse here, even with 5× more steps?** No clipping, small 200-step batches with one update each (noisy gradients), almost no entropy bonus, and γ = 0.99 (the landing bonus is far away).

**Q: Why is its loss so spiky?** The squared value error explodes when a crash (−100) appears in a short rollout.

**Q: Stability, speed, robustness: A2C vs. PPO vs. DQN?**
- Stability: PPO > DQN > A2C.
- Early speed per step: DQN fastest.
- Robustness (evaluation std): PPO ± 59, DQN ± 73, A2C ± 119.

**Q: What does the A2C video show?** Four episodes: two bad landings (tilted / off-pad), two perfect landings that come to rest. Hit or miss.

**Q: A2C vs. A3C?** A3C = asynchronous parallel workers; A2C = synchronous (wait for all, then update). Here a single environment.

### Cell 33: Task 5, head-to-head

**What it does.** Re-evaluates all three on 100 fresh episodes (env seeded 42): DQN 226.10 ± 73.14 (79%), PPO 226.44 ± 59.31 (85%), A2C 163.36 ± 119.45 (62%).

**Q: Fastest early?** DQN.

**Q: Smoothest / most oscillating?** PPO is smoothest; A2C oscillates most.

**Q: Best final behaviour?** PPO: the same mean as DQN but the most consistent.

**Q: ε-greedy vs. stochastic exploration?** ε-greedy: uniform random 10% of the time, undirected. Stochastic: in proportion to how good actions look, fading automatically, plus an entropy bonus.

**Q: How do the mechanisms show up?**
- Value-based argmax → jittery control (DQN).
- Policy gradient → smooth probabilities.
- The critic → lower variance than pure policy gradient.
- Off-policy replay → fast but less stable.
- On-policy → stable but data-hungry.
- Clipping → PPO the most stable.

**Q: Why is the DQN result 232 in cell 18 but 226 here?** Different evaluation envs/seeds; the difference is far smaller than the ± 73 spread.

### Cells 36–42: Task 6, CartPole

**What they do.** DQN, PPO and A2C on CartPole-v1, 150k steps each, then a head-to-head: all 500.00 ± 0.00, 100%.

**Q: Did all find good policies quickly?** Yes. CartPole is much easier: 4 observations, 2 actions, +1 per step, no landing sub-goal.

**Q: Is the ranking the same?**
- PPO is the most stable on both.
- DQN was fastest on LunarLander, but on CartPole it collapses mid-training.
- A2C, worst on LunarLander, is fine on CartPole.

The best algorithm depends on the task and the tuning.

**Q: Why does DQN collapse on CartPole?** Catastrophic forgetting: the buffer fills with "balanced" states, the Q-values for near-failure states drift, it fails again, and it relearns.

**Q: Why did PPO take longest in wall-clock time on CartPole (557 s)?** n_steps = 32 with 20 epochs means a gradient update every 32 steps: many more updates than on LunarLander.

### Bigger-picture questions

**Q: How does this lab connect to Labs 3 and 4?**
- DQN = Lab 3's Q-learning + a neural network instead of a table, with the replay buffer echoing Lab 3's offline Q-learning.
- A2C/PPO's critic = Lab 4's TD value prediction with a network instead of tile coding.

**Q: Why a neural network instead of tile coding?** Tile coding blows up in high dimensions: 8 dimensions × 10 tiles each = 10⁸ tiles per tiling. A network scales to many inputs and learns its own features.

**Q: Value-based vs. policy-based: when which?** Value-based (DQN) is only for discrete actions (you need max over a). Policy-based (PPO/A2C) also works for continuous actions (e.g. LunarLander continuous=True) and gives smooth stochastic policies.

**Q: What would you change to improve A2C?** More parallel environments (larger batches), an entropy bonus, γ = 0.999, a learning-rate schedule, or simply use PPO.

**Q: What would make the DQN and PPO landers come to rest instead of hovering on the pad?** More training, a higher γ so the +100 rest bonus is valued more, or less exploration noise at the end.

---

## Part 5. Glossary

| Term | Plain meaning | In Lab 5 |
|---|---|---|
| Deep RL | RL with neural networks as function approximators | All three algorithms |
| Observation | The state the agent sees | 8 numbers (LunarLander), 4 (CartPole) |
| Shaped reward | Feedback every step, not only at the end | LunarLander's reward |
| Solved | Return ≥ 200 | Success threshold |
| Truncation | Episode cut off by a time limit | 1000 steps (LunarLander), 500 (CartPole) |
| SB3 | Stable-Baselines3, a library of RL algorithms | DQN, PPO, A2C |
| DQN | Deep Q-Network: Q-learning with a neural net | Task 2 |
| Replay buffer | Memory of past transitions, sampled randomly | 50 000 transitions |
| Target network | Frozen copy of the Q-network for the targets | Synced every 50 steps |
| Deadly triad | Function approximation + bootstrapping + off-policy → can diverge | Why DQN needs its tricks |
| ε-greedy | Random action with probability ε | 1.0 → 0.1 |
| Policy gradient | Directly adjust action probabilities toward better actions | A2C, PPO |
| Actor | The policy network π(a\|s) | A2C, PPO |
| Critic | The value network V(s) | A2C, PPO |
| Advantage A | How much better than expected: r + γV(s′) − V(s) | A2C, PPO |
| Baseline | Something subtracted from the return to reduce variance | V(s) |
| GAE (λ) | Advantage that mixes TD and MC | PPO 0.98, A2C 1.0 |
| Entropy bonus | Reward for staying random (exploration) | PPO 0.01, A2C 1e-5 |
| Probability ratio r_t | π_new(a\|s) / π_old(a\|s) | PPO |
| Clipping | Limit r_t to [1 − ε, 1 + ε] | ε = 0.2 |
| Trust region | Only allow small policy changes per update | What clipping approximates |
| Rollout / n_steps | Data collected before an update | PPO 8192, A2C 200 |
| Epoch (PPO) | One pass over the rollout | 40 |
| On-policy | Learn only from the current policy's data | A2C, PPO |
| Off-policy | Can learn from data of other / older policies | DQN |
| Sample efficiency | How much performance per environment step | DQN best early |
| Deterministic evaluation | Test with the best action, no exploration | `deterministic=True` |
| Monitor | Wrapper that logs episode returns and lengths | Learning-curve data |
| Moving average MA(50) | Average of the last 50 values, to smooth the plot | Orange lines |
| Hovering phase | Agent avoids crashing but hasn't learned to land | Episode lengths ≈ 1000 |
| Catastrophic forgetting | Learning new data erases old knowledge | DQN on CartPole |
| Seed | Starting point of the random number generator | 42 |

---

## Part 6. Cheat sheet

### The environment
- **State:** x, y, vx, vy, angle, angular velocity, left leg, right leg
- **Actions:** 0 nothing, 1 left engine, 2 main engine, 3 right engine
- **Reward:** closer/slower/upright +, legs +10 each, main −0.3/frame, side −0.03/frame, crash −100, rest +100
- **Ends:** crash, off-screen, at rest, 1000 steps. **Solved ≥ 200**

### Formulas
- DQN: L = (r + γ max_a′ Q_θ⁻(s′, a′) − Q_θ(s, a))²
- Policy gradient: ∇J = E[∇ log π(a|s) · A]
- Advantage: A = r + γV(s′) − V(s)
- A2C/PPO loss: policy + ent_coef·entropy + vf_coef·value
- PPO: max E[min(r·A, clip(r, 1 − ε, 1 + ε)·A)], r = π_new/π_old, ε = 0.2

### Numbers
| | Eval return | Success | Steps | Time |
|---|---|---|---|---|
| Random | −193 ± 115 | 0% | — | — |
| DQN | 232 ± 77 (226 ± 73) | 83% (79%) | 200k | 652 s |
| PPO | 235 ± 52 (226 ± 59) | 90% (85%) | 200k | 252 s |
| A2C | 157 ± 118 (163 ± 119) | 59% (62%) | 1M | 978 s |
| CartPole (all three) | 500 ± 0 | 100% | 150k | 258 / 557 / 258 s |

### The comparison in one table
| | DQN | PPO | A2C |
|---|---|---|---|
| Family | Value-based | Actor–critic + clipping | Actor–critic |
| Policy | Off | On | On |
| Exploration | ε-greedy | Sampling + entropy | Sampling |
| Early speed | **Fastest** | Slow | Slow |
| Stability | Dip | **Smoothest** | Noisiest |
| Final | ≈ 226–232 | **≈ 226–235, most consistent** | ≈ 160 |
| Video | Fast centred, jitters on the pad | Slow careful, pad edge | Hit or miss |

### One-liners to say
- "Replay breaks the correlation between consecutive frames and reuses data; the target network stops the target from moving with every update."
- "The critic turns a noisy return into an advantage, 'better than expected', which lowers the variance of the policy gradient."
- "PPO's clipping stops rewarding changes beyond ±20%, so it can do 40 epochs on one batch without wrecking the policy."
- "DQN is the most sample-efficient early because it's off-policy; PPO is the most stable; A2C is the noisiest, even with 5× the steps."
- "On CartPole all three are perfect, but the stability ranking changes: there DQN collapses. The environment matters."

### Traps
- PPO is **on-policy**, even though it does 40 epochs per batch.
- Action 2 is the **main** engine, not action 1.
- The training curve contains exploration; quote the **deterministic evaluation** for final performance.
- A 1000-step episode is a **timeout**, not a crash.
- A2C got **1M** steps vs. 200k, so it's not a per-step fair comparison.
