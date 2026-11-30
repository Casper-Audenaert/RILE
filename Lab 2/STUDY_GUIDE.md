# Lab 2 study guide: reward, return, value, and the whole notebook

Read it top to bottom once. After that, Part 5 (the cheat sheet) is enough for a quick refresh.

1. Reward, return and value, from start to finish
2. What each value is in this lab (the real numbers)
3. The notebook cell by cell, with questions and answers
4. Glossary
5. Cheat sheet

---

## Part 1. Reward, return and value, from start to finish

### 1.1 The game loop

All of reinforcement learning is the same loop:

1. The **agent** (the decision maker) is in some situation: the **state**.
2. It picks an **action**.
3. The **environment** (the world) answers with two things: **where you end up next** and **a score for that step**.
4. Repeat until the game ends.

In Lab 2:

| RL word | Lab 2 |
|---|---|
| Agent | The routing logic that decides where to forward the packet |
| State | Which router currently holds the packet, e.g. (2,2) |
| Action | The direction to send it: U, D, L or R |
| Environment | The unreliable wireless network |
| Next state | Usually the router you aimed at, sometimes a sideways router (slip), sometimes the same router (failed send) |
| Score per step | −1 per send |
| End of the game | The packet reaches router (4,4) |

### 1.2 A tiny network we can solve by hand

Forget the 5×5 grid for a moment. Three routers in a line:

```
   A  ──►  B  ──►  GOAL
```

Rules:
- Every send costs **−1**.
- Each send works **50%** of the time. Otherwise the packet stays where it is.

### 1.3 Reward: the score for one step

The **reward** is the number you get after **one action**. Here it is always −1.

What it is for: **the reward defines the goal.** "−1 per send" means "use as few sends as possible". Nobody tells the agent "go to the goal fast". It only sees the −1s and has to work out the rest.

### 1.4 Return: the total score of one game

The **return** G is **the sum of all rewards in one game** (one **episode**). Let's play three games from A:

| Game | What happened | Rewards | Return G |
|---|---|---|---|
| 1 | A→B works, B→GOAL works | −1, −1 | **−2** |
| 2 | A fails, A→B works, B→GOAL works | −1, −1, −1 | **−3** |
| 3 | A fails, A fails, A→B, B fails, B→GOAL | −1 ×5 | **−5** |

Two things to notice:
- **Return = −(number of sends in that game).** That is why the Lab 2 numbers are negative.
- **The return is random.** Same start, same rules, different result, because the network is unreliable. One game is partly luck, so one return does not tell you how good a starting point really is.

### 1.5 Value: the average return

So we ask a better question: *"If I start here and play the same way many, many times, what return do I get on average?"* That average is the **value**, V(state).

**Way 1: play a lot and average.** Play 10 000 games from A and average the returns. You get about **−4**. This is **Monte Carlo** (Task 3, Part 4).

**Way 2: work it out with an equation, no playing needed.** Every state follows one rule:

> **value here = reward of this step + the average value of where you land next**

Work backwards from the goal:
- GOAL: the game is over, nothing more to pay → **V(GOAL) = 0**
- B: pay −1; half the time you land in GOAL (0), half the time you stay in B:
  V(B) = −1 + 0.5·0 + 0.5·V(B) → 0.5·V(B) = −1 → **V(B) = −2**
- A: pay −1; half the time you reach B (−2), half the time you stay in A:
  V(A) = −1 + 0.5·(−2) + 0.5·V(A) → 0.5·V(A) = −2 → **V(A) = −4**

Common sense agrees: each send works half the time, so each hop takes 2 tries on average. 2 hops × 2 tries = 4 sends → −4.

This is exactly **Task 2** (`evaluate_policy`). It writes this rule down for all 24 routers and solves all the equations at once. The rule is called the **Bellman equation**.

### 1.6 The value depends on the strategy (policy)

A value always belongs to a **policy**: the rulebook that says which direction to send at each router. Change the rulebook and the values change.

A silly rule like "at A, send away from B" never arrives: its value is −∞. In Lab 2, **Always-Right** gets close to that once the packet hits the right wall (Part 2.2 shows why).

### 1.7 Why we care about value

The value tells you **how good it is to be somewhere**. Once you know that, choosing is easy: at each router, send the packet in the direction that leads, on average, to the best value. That is **value iteration** (Task 4). It brings (0,0) from about 200 sends down to about 11.

### 1.8 The everyday version

Your commute:
- **Reward:** each red light costs −1 minute.
- **Return:** the total time of *today's* commute. Some days are lucky, some are not.
- **Value:** your *average* commute time from home with your usual route.
- **Better policy:** a smarter route that brings that average down.

---

## Part 2. What each value is in this lab

All numbers below come from the notebook's environment, `env = GridSSP(seed=0)`. A different seed creates different link probabilities and therefore different numbers.

### 2.1 The grid

```
  col:   0     1     2     3     4
row 0  (0,0)  ...                (0,4)     ← start (0,0) is top-left
row 1
row 2               (2,2)
row 3
row 4  (4,0)  ...                (4,4)     ← goal (4,4) is bottom-right
```

- A state is written (row, column).
- U = row − 1, D = row + 1, L = column − 1, R = column + 1.
- To get home you need to go **down 4 and right 4**: at least **8 sends** if nothing ever failed.

### 2.2 Transition probabilities: what one send does

Every router has its **own** probabilities for every action (generated randomly from the seed):
- intended direction: 0.5–0.8
- slip to each side: 0.05–0.10
- stay (failed send): whatever is left

**Example 1: (2,2) with 'U'** (Task 1 cell)

| Lands in | Probability | Meaning |
|---|---|---|
| (1,2) | 0.62 | went up, as intended |
| (2,1) | 0.10 | slipped left |
| (2,3) | 0.05 | slipped right |
| (2,2) | 0.23 | send failed, packet stays |

**Example 2: (0,4) with 'R', the wall trap.** (0,4) is in the top-right corner, so "right" is outside the grid and gets clipped back to (0,4).

| Lands in | Probability | Why |
|---|---|---|
| (0,4) | 0.74 | "right" bounces off the wall |
| (0,4) | 0.06 | slip "up" bounces off the top wall |
| (1,4) | 0.05 | slip "down": the only real progress |
| (0,4) | 0.15 | send failed |

So **95% of the time nothing happens**. This is why Always-Right is so bad.

### 2.3 Reward in this lab

In the code (`env.reward`):
- **−1** for every send that does **not** land in the goal,
- **0** for the send that lands in the goal.

`evaluate_policy` (Task 2) counts it slightly differently: **−1 for every send**, including the last one. See 2.7: the two differ by exactly 1.

### 2.4 Return in this lab (one episode)

| Where | What happened | Return printed |
|---|---|---|
| Task 3 Part 1: Always-Right from (0,0), seed 100 | 135 sends (stuck at the wall a long time) | `total_reward` = **−134** |
| Task 3 Part 2: 70% R / 30% D from (2,2), seed 100 | 4 sends | **−3** |
| Task 3 Part 4: Always-Right, 100 episodes | average of 100 returns | **−226.4** (227.4 sends on average) |
| Same, 2000 episodes (our run) | average of 2000 returns | **−194.0 ± 7.8** |

Return = −(sends − 1) here, because the last send is free in `env.reward`.

### 2.5 Value in this lab (the heatmaps)

Read each number as **"minus the average number of sends from this router"**.

**Always-Right, V^R (Task 2)**

```
          col 0    col 1    col 2    col 3    col 4
row 0    -196.3   -196.6   -198.3   -199.0   -200.0
row 1    -171.3   -173.4   -175.3   -177.4   -181.0
row 2    -128.3   -128.2   -125.4   -126.7   -129.4
row 3     -72.3    -70.8    -65.5    -64.5    -61.1
row 4     -28.7    -23.4    -14.6     -6.7      0.0
```

- **Bottom row is good:** "right" leads straight to the goal.
- **The higher up, the worse:** the packet first runs into the right wall, then drifts down only by lucky slips (≈ 5% per send).
- Within a row the values are almost the same: getting to the wall is fast; the time is lost *at* the wall.

**Always-Down, V^D (Task 2, Part 2; the notebook stores it in `V_up`)**

```
          col 0    col 1    col 2    col 3    col 4
row 0    -203.2   -185.3   -144.4    -88.7    -38.3
row 1    -204.7   -186.1   -144.5    -85.3    -28.3
row 2    -205.5   -188.7   -146.8    -82.8    -16.7
row 3    -205.5   -190.2   -149.4    -81.5    -10.0
row 4    -205.4   -192.9   -152.9    -76.7      0.0
```

The mirror image: the **right column is good**; the further left, the worse, because the packet gets stuck at the bottom wall.

**Optimal, V\* (Task 4, value iteration)**

```
          col 0    col 1    col 2    col 3    col 4
row 0     -10.2     -9.0     -7.4     -6.7     -6.1
row 1      -9.3     -7.5     -6.0     -5.0     -4.2
row 2      -8.0     -6.3     -4.7     -3.7     -2.1
row 3      -6.7     -5.2     -3.4     -2.0     -0.7
row 4      -5.4     -4.0     -2.1     -0.5      0.0
```

- The values rise **smoothly toward the goal**, by roughly 1–1.5 per hop (more than 1 because sends sometimes fail).
- From (0,0): about **11 sends** instead of about 200 (−10.2 here, plus the free last send, see 2.7).
- At every router it is better than or equal to both fixed policies. That is what "optimal" means.

### 2.6 The optimal policy (print it with the one-liner in PREP §2)

```
       col 0  col 1  col 2  col 3  col 4
row 0    R      R      D      D      D
row 1    D      R      D      D      D
row 2    R      R      D      R      D
row 3    R      R      R      D      D
row 4    R      R      R      R      G
```

- Only **R** and **D**: going up or left only adds sends.
- The mix of R and D is chosen **router by router**, picking the link that works better at that router.
- In the right column it always says D and in the bottom row always R, so it never pushes into a wall.

### 2.7 The "off by one" detail (only if asked)

- `evaluate_policy` (Task 2) charges −1 for **every** send. V = −(expected sends).
- `env.reward`, `simulate` (Task 3) and `value_iteration` (Task 4) charge **0 for the last send**, the one into the goal. V = −(expected sends − 1).
- Every episode has exactly one last send, so the two always differ by **exactly 1**. Example: Always-Right from (0,0) is −196.3 in Task 2, which is −195.3 in the simulator's convention. That fits the MC result of −194.0 ± 7.8.

### 2.8 All the key numbers together

| Quantity | Value |
|---|---|
| Reward per send | −1 (0 for the send into the goal in `env.reward`) |
| Best case without failures | 8 sends |
| V^R(0,0), Always-Right | −196.3 |
| V^D(0,0), Always-Down | −203.2 |
| V\*(0,0), optimal | −10.2 (≈ 11 sends) |
| MC, Always-Right, 100 episodes | −226.4 (noisy) |
| MC, 2000 episodes | R: −194.0 ± 7.8, D: −195.9 ± 7.8 |
| Value iteration | 47 sweeps to tolerance 1e-8 |
| (2,2) 'U' | 0.62 up, 0.10 left, 0.05 right, 0.23 stay |
| (0,4) 'R' | 95% stay, 5% down |

---

## Part 3. The notebook cell by cell, with questions

### Cell 2: setup (`GridSSP` and helpers)

**What it does.** It builds the whole world:
- `_generate_probs`: draws the per-router, per-action probabilities from the seed.
- `transition_probs(s, a)`: lists where a send from s with action a can land, with probabilities. Moves off the grid are clipped (you stay).
- `reward(s, a, s')`: −1, or 0 if s' is the goal.
- `evaluate_policy(policy)`: exact values by solving the equations (Task 2).
- `value_iteration()`: the optimal values and policy (Task 4).
- `step` / `simulate`: play one send / one whole episode with random draws (Task 3).
- `build_policy`, `plot_value_function`, `run_many_simulations`, `animate_simulation`: helpers.

**Q: Why is it called `GridSSP`?**
SSP = **stochastic shortest path**. You want the shortest route (fewest sends), but the moves are random (stochastic). There is a goal that ends the game, and every step costs something.

**Q: What does the seed do?**
It fixes the random link probabilities. `GridSSP(seed=0)` always builds the same network; another seed builds a different network with different numbers.

### Task 1: identify the MDP (transition bar plot)

**What it does.** It prints and plots `transition_probs((2,2), 'U')`. Change `state` and `action` to explore.

**Q: What are the states, actions, transitions and rewards?**
- States: the 25 routers; (4,4) is the absorbing goal.
- Actions: U, D, L, R.
- Transitions: intended 0.5–0.8, each sideways slip 0.05–0.10, otherwise stay. Different for every router and action.
- Reward: −1 per send (0 into the goal).

**Q: What does "absorbing" mean?**
Once the packet is in (4,4), it stays there forever with no more cost. The game is over.

**Q: Is it Markov?**
Yes. Where the packet goes next depends only on the current router and action, not on the route it took before.

**Q: What does a high stay probability mean in networking terms?**
The transmission failed (interference, congestion, packet loss) and has to be repeated. It costs a send and makes no progress. A smart policy avoids such links.

**Q: What does a slip mean?**
A neighbouring router you did not aim at picked up the packet.

### Task 2: evaluate fixed policies with a linear system

**What it does.** `build_policy(env.states, 'R')` makes the rulebook "always R". `env.evaluate_policy` computes its exact values, and `plot_value_function` draws the heatmap. Then the same for 'D'.

**Q: What is a policy here?**
A rulebook: for every router, which direction to send. "Always R" is the simplest possible one.

**Q: What does V^R(2,2) = −125.4 mean?**
Starting at (2,2) and always sending right, it takes on average about 125 sends to deliver the packet.

**Q: How is the value computed?**
With the Bellman equation for a fixed policy: value here = −1 + Σ (probability of landing in s') × V(s'). That is one equation per router, so 24 equations with 24 unknowns, solved together as a linear system (I − P)·v = R.

**Q: Why must V(goal) be 0?**
Nothing more is paid after arriving. Mathematically, with γ = 1 the equations alone don't fix the values (you could add any constant). Setting V(goal) = 0 pins them down.

**Q: What is a proper policy? Give an improper one.**
Proper = gets the packet home with probability 1 from every router. Always-Up is improper: once in the top row, "up" is clipped, slips only move it left and right along that row, so it never arrives. Its value is −∞ and the equations have no solution.

**Q: Why are Always-Right and Always-Down so bad (≈ −200)?**
They reach a wall quickly and then push into it. At (0,4), 'R' does nothing 95% of the time; only the 5% "slip down" makes progress, and the packet can slip back up too. It's a slow random drift along the wall.

**Q: Which is better?**
They are similar. From (0,0) Always-Right is slightly better (−196 vs. −203). Each is good only where its direction leads straight to the goal: the bottom row for R, the right column for D.

**Q: Is there another way to compute these values?**
Yes, iteratively: start at 0 and repeatedly apply "value = −1 + average next value" until nothing changes. Same answer; cheaper for big problems, but approximate.

### Task 3: simulate and estimate values (Monte Carlo)

**What it does.**
- **Part 1:** one episode of Always-Right from (0,0) (seed 100). Prints whether it arrived, the steps, the return (−134) and the path.
- **Part 2:** one episode of a **stochastic policy** (70% R, 30% D) from (2,2): 4 sends, return −3.
- **Part 3 (optional):** animates one episode.
- **Part 4:** `run_many_simulations` plays many episodes (each with its own seed) and averages the returns. That average is the Monte Carlo estimate of the value.

**Q: What is an episode? What is a trajectory?**
An episode is one complete game, from the start until the goal. A trajectory is the list of what happened in it: state, action, reward, next state, …

**Q: Why does each run give a different trajectory?**
The landing spot of each send is drawn at random from the transition probabilities. With a stochastic policy the action is drawn at random too. Same seed → same draws → same trajectory.

**Q: What is a stochastic policy?**
A rulebook that gives probabilities instead of one fixed action, e.g. "R with 70%, D with 30%".

**Q: How does averaging estimate the value?**
The value *is* the average return. Each episode gives one random return, and by the law of large numbers the average of many returns gets closer and closer to the true value. The error shrinks like 1/√(number of episodes).

**Q: Why did 100 episodes give −226 instead of −196?**
Noise. Some episodes get stuck at the wall for hundreds of sends, so returns vary a lot, and 100 is too few. With 2000 episodes we got −194.0 ± 7.8, which matches (also see the off-by-one detail in 2.7).

**Q: Why is this "reinforcement learning" and Task 2 is not?**
Monte Carlo never looks at the transition probabilities. It only watches what happens and averages the scores. Learning from experience only = RL (model-free). Task 2 needs the full probability table (model-based).

**Q: What does "success rate 1.0" mean?**
All episodes reached the goal within `max_steps`. Both fixed policies are proper; they are just slow.

### Task 4: value iteration (optimal value and policy)

**What it does.** `env.value_iteration(tol=1e-8)` returns `V_opt` (the best possible values), `pi_opt` (the best direction at every router) and `info` (47 iterations). Then it draws the heatmap.

**Q: What does "optimal" mean?**
A policy is optimal if **no other policy does better from any router**. V\*(s) is the best value any policy can reach from s, and π\* reaches it everywhere at the same time.

**Q: How does value iteration work?**
1. Start with V = 0 everywhere.
2. For each router, try all 4 directions: "−1 (or 0 into the goal) + average of the neighbours' current values". Keep the **best** one.
3. Repeat. Each sweep spreads "how far is the goal" one more hop outward, like ripples.
4. Stop when nothing changes by more than 1e-8 (47 sweeps here).

**Q: What is the difference with Task 2?**
Task 2: the rulebook is fixed; compute how good it is (**evaluation**). Task 4: find the best rulebook (**control**). The only difference in the formula is the **max** over actions.

**Q: How do you get the policy from the values?**
At each router, pick the direction with the best "this send + average value of where I land". This is called acting **greedily** with respect to V\*.

**Q: Why does π\* use only R and D?**
Going up or left only adds sends. π\* chooses between R and D per router based on which link works better there, and it never pushes into a wall.

**Q: Why −10.2 and not −8?**
8 is the minimum without failures. Sends sometimes fail or slip, so on average it takes about 11. (−10.2 because the last send is free in this convention.)

**Q: Is value iteration reinforcement learning?**
No. It is **dynamic programming**: it needs the full model (all probabilities and rewards). Monte Carlo in Task 3 is the RL part.

**Q: Value iteration vs. policy iteration?**
Policy iteration alternates "evaluate the current policy exactly (Task 2)" and "improve it greedily". Fewer iterations, but each is more expensive. Value iteration does one cheap max-update per sweep.

### More "explain the basics" questions

**Q: Reward vs. return vs. value, one line each?**
Reward = score of one send (−1). Return = total of one delivery (minus its number of sends). Value = average return from a router under a policy (minus the expected number of sends).

**Q: Which of the three are random?**
Reward and return are random (they depend on the dice). The value is not, because it is an average (an expectation).

**Q: Why are all values negative, and is −10 better than −196?**
Every send is a cost, so totals are negative. Closer to 0 = fewer sends = better. −10 beats −196.

**Q: What is γ (gamma) and why is it 1 here?**
The discount: how much future rewards count. γ = 1 means a send later costs as much as a send now, so the value is simply minus the number of sends. That works because every proper policy reaches the goal, so the total stays finite.

**Q: What changes if γ < 1?**
Future costs count less. Values are always finite, even for improper policies, and no "V(goal) = 0" trick is needed. But the value is no longer exactly minus the number of sends.

**Q: What is V^π vs. V\*?**
V^π: how good a *given* policy π is. V\*: the best possible over all policies. V\*(s) ≥ V^π(s) everywhere.

**Q: What is a Q-value (if asked)?**
Q(s, a) is the value of *first sending in direction a* from s, then following the policy. Value iteration computes Q for all 4 directions and keeps the max: V\*(s) = max_a Q(s, a).

---

## Part 4. Glossary

| Term | Plain meaning | In Lab 2 |
|---|---|---|
| Agent | The decision maker | The routing logic |
| Environment | The world that reacts to actions | The unreliable network (`GridSSP`) |
| State s | The current situation | The router holding the packet, e.g. (2,2) |
| Action a | A choice the agent can make | U, D, L, R |
| Transition P(s'∣s,a) | Probability of landing in s' after action a in s | 0.5–0.8 intended, 0.05–0.10 per slip, rest stay |
| Slip | Landing on a sideways neighbour | Another router picked up the packet |
| Stay | Not moving | Failed transmission |
| Clipping | A move off the grid keeps you in place | Pushing into a wall |
| Terminal / absorbing state | Where the game ends and nothing more happens | (4,4) |
| Reward r | Score of one step | −1 per send (0 into the goal) |
| Episode | One complete game | One delivery from start to (4,4) |
| Trajectory | The list of states, actions, rewards in one episode | `out['states']` |
| Return G | Sum of the rewards in one episode | −(sends − 1), e.g. −134 |
| Discount γ | How much future rewards count | 1 (all sends count equally) |
| Policy π | Rulebook: what to do in each state | `pi_right`, `pi_down`, `pi_opt` |
| Deterministic policy | Always the same action in a state | Always-R |
| Stochastic policy | Picks actions with probabilities | 70% R / 30% D |
| Proper policy | Reaches the goal with probability 1 | Always-R, Always-D (slow), π\* |
| Improper policy | May never reach the goal | Always-U, Always-L |
| Value V^π(s) | Average return from s following π | −(expected sends), e.g. −196.3 |
| Optimal value V\*(s) | Best value any policy can reach from s | −10.2 at (0,0) |
| Optimal policy π\* | A policy that reaches V\* everywhere | Only R and D (grid in 2.6) |
| Q-value Q(s,a) | Value of doing a first in s, then following the policy | Used inside value iteration |
| Bellman equation | "Value here = reward now + average value next" | What Task 2 solves |
| Policy evaluation | Computing V^π for a fixed π | Task 2 |
| Linear system | Solving all Bellman equations at once | (I − P)v = R |
| Monte Carlo | Estimate a value by averaging returns of many episodes | Task 3, Part 4 |
| Model-based | Needs P and R | Task 2, Task 4 |
| Model-free | Only needs experience (samples) | Task 3 (Monte Carlo) |
| Dynamic programming | Solving with the model by repeated backups | Value iteration |
| Value iteration | Repeat "best action's value" updates until stable | Task 4, 47 sweeps |
| Greedy | Pick the action that looks best now | π\* from V\* |
| MDP | States + actions + transitions + rewards (+ γ) | The routing problem |
| SSP | MDP with a goal, positive costs, γ = 1 | `GridSSP` |
| Markov property | Next step depends only on the current state and action | Yes, here |

---

## Part 5. Cheat sheet

### The three words
- **Reward** = one send = **−1**
- **Return** = one delivery = sum of rewards = **−(sends)**; random
- **Value** = average return from a router = **−(expected sends)**; not random

### Formulas
- Return (γ = 1): G = r₁ + r₂ + … + r_T
- Value: V^π(s) = E[G ∣ start in s, follow π]
- Bellman (fixed policy): V^π(s) = Σ_{s'} P(s'∣s,π(s)) · [r + γ·V^π(s')]
- Linear system: (I − P_T)·v_T = R_T, with V(goal) = 0
- Monte Carlo: V̂(s₀) = (1/n)·Σ Gᵢ; error ≈ σ/√n
- Bellman optimality: V\*(s) = max_a Σ_{s'} P(s'∣s,a) · [r + γ·V\*(s')]
- Greedy policy: π\*(s) = argmax_a Σ_{s'} P(s'∣s,a) · [r + γ·V\*(s')]

### Numbers
| | Value |
|---|---|
| V(0,0) Always-R / Always-D / optimal | −196.3 / −203.2 / −10.2 |
| MC (2000 eps) R / D | −194.0 ± 7.8 / −195.9 ± 7.8 |
| MC (100 eps) R | −226.4 (too few episodes) |
| Value iteration | 47 sweeps, tol 1e-8 |
| (2,2) 'U' | 0.62 / 0.10 / 0.05 / 0.23 stay |
| (0,4) 'R' | 95% stay (wall trap) |
| Minimum sends | 8 |

### Which task does what
| Task | Question | Method | Needs the model? |
|---|---|---|---|
| 1 | What is the MDP? | Look at P(s'∣s,a) | — |
| 2 | How good is a fixed policy? | Solve the linear system (exact) | Yes |
| 3 | Same question, from experience | Monte Carlo averaging | **No** (RL) |
| 4 | What is the best policy? | Value iteration (DP) | Yes |

### One-liners to say
- "Reward is −1 per send, return is the total of one delivery, value is the average return from a router."
- "Always-Right is bad because it gets stuck pushing into the right wall: 95% of sends do nothing there."
- "Monte Carlo is model-free: it only averages observed returns. With more episodes it converges to the linear-system value."
- "Optimal means best from every router at once. Value iteration finds it by repeating the Bellman optimality update until it stops changing."
- "π\* uses only R and D, chosen per router by link quality, and never pushes into a wall."

### Traps
- Rewards are negative: **closer to 0 is better**.
- `V_up` in the notebook holds the **Always-Down** values.
- Task 2 counts the last send as −1; the simulator and value iteration count it as 0 → difference of exactly 1.
- Value iteration is **not** RL (it needs the model); Monte Carlo is.
