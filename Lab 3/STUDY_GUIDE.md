# Lab 3 study guide: FrozenLake from start to finish

Read it top to bottom once. After that, Part 6 (the cheat sheet) is enough for a quick refresh.

1. Reward, return and value from start to finish (FrozenLake version)
2. The learning methods explained simply: MC, TD, SARSA, Q-learning, offline
3. What each value is in this lab (the real numbers)
4. The notebook cell by cell, with the questions he could ask
5. Glossary
6. Cheat sheet

---

## Part 1. Reward, return and value from start to finish

### 1.1 The game

You walk across a frozen lake from the start S to the goal G. Some squares are holes H. The ice is **slippery**: when you choose a direction, you go that way only **1/3** of the time; the other 2/3 you slide 90° to the left or right (1/3 each). You never slide backwards.

The lake in this lab (4×4):

```
        col 0  col 1  col 2  col 3
row 0     S      F      F      F
row 1     F      H      F      H
row 2     F      F      F      H
row 3     H      F      F      G
```

S = start, F = frozen (safe), H = hole (game over), G = goal (game won).

| RL word | FrozenLake |
|---|---|
| Agent | The walker |
| State | The square you stand on: 16 squares, numbered 0–15 (state = 4·row + col) |
| Action | 0 = LEFT, 1 = DOWN, 2 = RIGHT, 3 = UP |
| Environment | The slippery lake (`gymnasium` FrozenLake-v1) |
| End of the game | Falling in a hole, or reaching G |

### 1.2 Reward: the score for one step

- **+1** for the step that lands on G.
- **0** for every other step, including falling into a hole.

So, unlike Lab 2, there is no cost per step. The only thing that counts is *whether* you reach the goal.

### 1.3 Return: the total score of one game

The return G is the sum of the rewards in one episode. Because there is at most one +1 per episode:

- Episode ends in **G** → return **1**
- Episode ends in a **hole** → return **0**

A random walker's returns look like 0, 0, 0, 0, 0, 1, 0, 0, … Each return is random (slippery ice + random choices).

### 1.4 Value: the average return = the probability of success

The value V(s) is the average return from s. The average of a list of 0s and 1s is **the fraction of 1s**. So in this lab:

> **V(s) = the probability of reaching the goal from s (before falling into a hole).**

V(start) = 0.014 means a random walker makes it 1.4% of the time.

### 1.5 A tiny example you can solve by hand

Imagine a square where your move goes to G with 1/3, into a hole with 1/3, and leaves you where you are with 1/3. The Bellman rule "value here = reward now + average value of where you land":

V = 1/3·(1 + 0) + 1/3·0 + 1/3·V → (2/3)·V = 1/3 → **V = 0.5**

Makes sense: each try is a 50/50 race between "goal" and "hole".

### 1.6 Value vs. Q-value

- **V(s)**: how good it is to **stand** on s.
- **Q(s, a)**: how good it is to **press action a** on s, then continue with the policy.

With Q you can pick moves directly: take the action with the highest Q. That's why the control methods (SARSA, Q-learning) learn Q, not V.

### 1.7 Why γ = 1 is fine here

γ (gamma) says how much later rewards count. With γ = 1 a later success counts as much as a quick one. That is fine because every episode ends (hole or goal) and the return is always 0 or 1, so nothing becomes infinite.

---

## Part 2. The learning methods explained simply

The lab has two kinds of questions:
- **Prediction** (Tasks 1–2): the policy is fixed (random walking). *How good is it?* → learn V.
- **Control** (Tasks 3–4): *What is the best way to walk?* → learn Q, then act greedily.

### 2.1 Exact solution (Task 1)

If you know all the slip probabilities, you can write the Bellman equation for every non-terminal square and solve all of them at once: (I − Q)·v = r. This gives the **true values**, the answer key that Task 2 compares against. It needs the model, so it is not learning.

### 2.2 Monte Carlo (MC): learn after the whole episode

1. Walk a full episode.
2. Look at the result: G = 1 or 0.
3. For every square you visited (only its **first** visit in that episode), add that result to the square's running average.

Like grading a student only on the final exam: fair (unbiased), but you have to wait, and one exam is noisy (each G is just 0 or 1).

### 2.3 TD(0): learn after every step

After each step from s to s' with reward r:

V(s) ← V(s) + α · [ r + V(s') − V(s) ]

- r + V(s') is the **target**: "what I just got + what I currently think of where I landed".
- The bracket is the **TD error** δ: how surprised you are.
- α (step size) is how far you move toward the target.

**Tiny example:** V(3,2) = 0 at the start. You step from (3,2) onto G and get r = 1; V(G) = 0. With α = 0.1:
V(3,2) ← 0 + 0.1·(1 + 0 − 0) = **0.1**. Next time you step from (2,2) to (3,2), V(2,2) is pushed toward 0.1. Knowledge flows backward from the goal, one step at a time.

Using your own estimate V(s') inside the target is called **bootstrapping**. It means faster feedback and less noise, but the target is biased while V(s') is still wrong.

Like updating your arrival time at every traffic light, instead of only when you arrive.

### 2.4 Step size α: how much to trust the newest experience

| Schedule | Formula | Behaviour |
|---|---|---|
| Constant | α = α₀ | Fast, but never settles: keeps jumping with each new noisy sample |
| Inverse | α = α₀ / (1 + N(s)) | Very smooth, but slow: steps shrink too fast |
| Inverse square root | α = α₀ / √(1 + N(s)) | The best compromise here |

N(s) = how many times state s has been updated. A shrinking α converges to the true values if **Σα = ∞** (you can always still get anywhere) and **Σα² < ∞** (the noise dies out): the Robbins–Monro conditions.

### 2.5 SARSA and Q-learning: learning how to act

Both learn Q(s, a) while walking with **ε-greedy** (best action most of the time, random with probability ε = 0.1). The only difference is the **target**:

| | Target | In words |
|---|---|---|
| SARSA | r + Q(s', **a'**) | a' = the action I will *actually* take next (maybe a random one) |
| Q-learning | r + **max**_a' Q(s', a') | the *best* action at s', whatever I actually do next |

**Tiny example:** at s', Q(s', ·) = [LEFT 0.2, DOWN 0.6, RIGHT 0.3, UP 0.1], and the agent explores and picks LEFT.
- SARSA target: r + 0.2 (it includes the clumsy random move)
- Q-learning target: r + 0.6 (it assumes I'll play my best)

So:
- **SARSA is on-policy**: it learns the value of the way it actually walks (exploration included), so it becomes careful.
- **Q-learning is off-policy**: it walks one way (ε-greedy) but learns about another (the greedy, best way). It learns the optimal Q\* directly.

### 2.6 Offline Q-learning (Task 4)

Record a **logbook** first: 1000 episodes of a random walker = 7920 transitions (s, a, r, s', done). Then run Q-learning **only on that logbook**, 10 passes (**epochs**), without ever touching the lake again.

It works because Q-learning's target uses max Q(s', ·), not "what the random walker did next". All it needs is that every action has been tried in every square at least now and then, and random walking guarantees that.

### 2.7 From Q to a policy

**Greedy policy**: in every square, press the action with the highest Q. No randomness.

---

## Part 3. What each value is in this lab

### 3.1 Reward, return and value

| | In FrozenLake |
|---|---|
| Reward | +1 for stepping onto G, 0 otherwise |
| Return | 1 (reached G) or 0 (fell in a hole) |
| Value V(s) | Probability of reaching G from s |
| Q(s, a) | Probability of reaching G if you press a in s and then follow the policy |

### 3.2 True value of the random policy (Task 1)

```
          col 0   col 1   col 2   col 3
row 0     0.014   0.012   0.021   0.010
row 1     0.016   H       0.041   H
row 2     0.035   0.088   0.142   H
row 3     H       0.176   0.439   G
```

- **Start: 0.014** → a random walker reaches G 1.4% of the time.
- **(3,2), next to the goal: 0.439**, the highest.
- Values drop quickly with distance: every extra step is another chance to slip into a hole.
- Holes and G show 0: they are terminal, nothing more is collected *from* them (the +1 is earned on the step *into* G, so it counts for the square before).

### 3.3 Task 2 results (MC vs. TD)

Error = MSE (mean squared error) between the estimates and the true grid above; lower is better.

| Method | Final error | Behaviour |
|---|---|---|
| TD constant α = 0.2 | ≈ 2–5·10⁻³ | Fastest start, then stuck jumping around |
| TD constant α = 0.05 | ≈ 3–5·10⁻⁴ | Slower start, lower noise |
| TD 1/(1+N) | ≈ 5·10⁻⁴ | Very smooth, slow |
| TD 1/√(1+N) | ≈ 2–3·10⁻⁴ | Best compromise |
| MC vs. TD (inverse, α₀ = 5) | both ≈ 1–1.5·10⁻⁴ | MC does fine: episodes are short |

The MC snapshot grids stay at **0** for a while: until a successful episode arrives, every return is 0. Then they light up from the goal backward.

### 3.4 Task 3 results (SARSA vs. Q-learning)

Settings: 10 000 episodes, α = 0.1, ε = 0.1, γ = 1. Every 50 episodes the greedy policy is tested on 300 episodes.

| | SARSA | Q-learning |
|---|---|---|
| Reaches ≈ 0.7 success | after ≈ 2000 episodes | after ≈ 1000 episodes |
| Levels off | ≈ 0.65–0.75 | ≈ 0.65–0.75 |
| Curve | smoother | spikier (deeper dips) |
| Best possible | 0.82 | 0.82 |

### 3.5 Task 4 results (offline Q-learning)

**Data:** 1000 random episodes → **7920 transitions**.

**True start value of the greedy policy after each epoch:**

| Epoch | 1 | 2 | 3 | 4 | 5–10 |
|---|---|---|---|---|---|
| V(start) | 0.336 | 0.583 | 0.625 | 0.780 | **0.824** |

From epoch 5 on, it is **0.824 = the optimal value**. Compare: random walking 0.014.

**The learned greedy policy** (holes and G marked; their action doesn't matter):

```
        col 0  col 1  col 2  col 3
row 0     L      U      U      U
row 1     L      H      L      H
row 2     U      D      L      H
row 3     H      R      D      G
```

**True value of that policy** (success probability from each square):

```
          col 0   col 1   col 2   col 3
row 0     0.824   0.824   0.824   0.824
row 1     0.824   H       0.529   H
row 2     0.824   0.824   0.765   H
row 3     H       0.882   0.941   G
```

**max_a Q(s, a)** (the heatmap we added in the last cell):

```
          col 0   col 1   col 2   col 3
row 0     0.654   0.640   0.619   0.607
row 1     0.655   H       0.432   H
row 2     0.659   0.672   0.621   H
row 3     H       0.749   0.817   G
```

It is **lower** than the true values (0.654 vs. 0.824 at the start): Q is still underestimated after 10 epochs with α = 0.1. But the **ranking** of the actions is right, and that is all the greedy policy needs.

**Q-values at two squares** (LEFT, DOWN, RIGHT, UP):
- Start (0,0): 0.654, 0.651, 0.650, 0.649. Almost a tie; LEFT wins.
- (3,2), next to G: 0.731, **0.817**, 0.791, 0.720 → DOWN.

### 3.6 Why the optimal policy looks strange

Rule of thumb: **pick the action whose three possible outcomes (intended + two sideways slips) contain no hole.**

- **Top row: UP, into the wall.** The outcomes are "stay" (wall), slide left or slide right. You can never go down into row 1, so you can never fall into (1,1) or (1,3). That's why the whole top row has the same value 0.824.
- **(0,0): LEFT, into the wall.** The outcomes are "stay", "stay" (up is a wall too) or slide **down** to (1,0), which is safe. This is how you leave the top row safely.
- **(1,0): LEFT.** Stay, up to (0,0), or down to (2,0). Never right into the hole (1,1).
- **(2,0): UP.** Up to (1,0), stay, or right to (2,1). Never down into the hole (3,0).
- **(2,1): DOWN.** (3,1), (2,0) or (2,2). All safe.
- **(3,1): RIGHT.** (3,2), up to (2,1), or stay. All safe.
- **(3,2): DOWN, not RIGHT!** DOWN gives: stay (wall), left to (3,1), or right **onto G**. RIGHT would give: G, up to (2,2), or stay. Both reach G with 1/3, but DOWN never moves you back up. That's why V = 0.941.
- **(1,2): the only risky square.** It has a hole on both sides, so every action has at least a 1/3 hole chance. LEFT is one of the least bad: V = 0.529. The 18% failure from the start comes from sometimes sliding through (1,2).

---

## Part 4. The notebook cell by cell, with the questions he could ask

### Cells 1–3: setup and demo

**What they do.** Cell 1 is an optional `pip install` (commented out). Cell 2 creates the FrozenLake environment and functions to record and animate a walk. Cell 3 animates a random walker on the slippery 4×4 lake.

**Q: What does "slippery" mean exactly?**
You go in the chosen direction with 1/3, and slide 90° left or right with 1/3 each. Never backwards. Bumping into the edge means you stay.

**Q: What do you see in the animation?**
The walker often doesn't go where it wanted, wanders around and usually falls into a hole.

### Cell 5: Task 1, the true value of the random policy

**What it does.** For the random policy (each action ¼), it builds the transition matrix between the 10 non-terminal squares (Q) and the one-step chance of entering G (r), then solves (I − Q)·v = r. Shows the value grid (3.2).

**Q: What does V(s) mean here?**
The probability that a random walker starting at s reaches the goal before a hole. Because the return is 1 or 0 with γ = 1, the average return is the success probability.

**Q: Why are holes and the goal 0?**
They are terminal: nothing more is collected from them. The +1 is paid on the step *into* G, so it counts for the square before G.

**Q: Which squares have the highest values, and why?**
Close to G and away from holes: (3,2) = 0.439, (3,1) = 0.176, (2,2) = 0.142. Far squares need many steps, and each step is a chance to fall.

**Q: Is the random policy proper? What if (I − Q) were singular?**
Yes, proper: from every square there's a path with positive probability to a hole or the goal, so every episode ends. If (I − Q) were singular, some squares would trap the walker forever (e.g. always-UP in the top row: it only slides along the wall), and the values would not be uniquely defined.

**Q: Is this learning?**
No. It uses the full model (all slip probabilities). It is the answer key for Task 2.

### Cells 7–11: Task 2, MC vs. TD(0)

**What they do.**
- Cell 7 defines the algorithms: first-visit MC and TD(0) with three step-size schedules.
- Cell 8: MC for 10 000 episodes, showing the value grid every 200 episodes.
- Cell 9: TD(0) for 2000 episodes; change `SCHEDULE`.
- Cell 10: error vs. episodes for four TD settings (5 trials each, mean ± std, then log scale).
- Cell 11: MC against one TD setting (`TD_SCHEDULE`, `TD_ALPHA0`).

**Q: Explain the main steps of MC.**
Play a full episode. Walk backwards through it computing the return G. At the first visit of each square, add G to that square's average.

**Q: Explain the main steps of TD(0).**
After every step: target = r + V(s') (just r if the episode ended). Move V(s) a fraction α toward the target.

**Q: Difference between MC and TD?**

| | MC | TD(0) |
|---|---|---|
| When it updates | After the episode | After every step |
| Target | Real return G (0 or 1) | r + V(s'), uses its own guess |
| Bias | Unbiased | Biased while V(s') is wrong |
| Variance | High | Lower |
| Works for never-ending tasks? | No | Yes |

**Q: What is bootstrapping?**
Using your own current estimate (V(s')) to update another estimate. TD does it; MC doesn't.

**Q: Why does the MC grid stay at 0 early on?**
Rewards are sparse. Until an episode actually reaches G, every return is 0, so every average is 0.

**Q: Why does constant-α TD never reach zero error?**
The step never shrinks, so every new noisy sample keeps moving the estimate. It jiggles around the true value with a noise level proportional to α.

**Q: What do decreasing step sizes do? Which is best?**
They average out the noise, so the estimates settle on the true values. 1/(1+N) shrinks too fast (smooth but slow); 1/√(1+N) shrinks more slowly, learns faster and still converges. Here 1/√(1+N) was best.

**Q: What are the Robbins–Monro conditions?**
Σα = ∞ and Σα² < ∞. The first lets you still reach any value; the second makes the noise die out. 1/N and 1/√N both satisfy them; a constant α fails the second.

**Q: Which is faster early, which more stable late?**
TD with a large constant α is fastest early. Decreasing-α TD and MC are most stable late.

**Q: Which would you use for a continuing (never-ending) task?**
TD. MC needs the end of the episode to know G.

**Q: First-visit vs. every-visit MC?**
First-visit uses only the first time a square appears in an episode: independent, unbiased samples. Every-visit uses all visits: slightly biased, more data. Both converge.

**Q: Why mean ± std over 5 trials, and why a log scale?**
One run is noisy, so averaging 5 shows the typical behaviour and the band shows the spread. The log scale makes small errors (10⁻³ vs. 10⁻⁴) visible.

**Q: Why does MC do as well as TD here?**
Episodes are short, so waiting for the end costs little. TD's advantage grows with long episodes.

### Cells 13–14: Task 3, SARSA vs. Q-learning

**What they do.** Cell 13 has helpers: argmax with random tie-breaking, ε-greedy action choice, a success-rate test (300 greedy episodes) and a moving average for the plot. Cell 14 trains SARSA and Q-learning for 10 000 episodes and plots the success rate.

**Q: Explain the main steps of SARSA.**
Choose a ε-greedily → step, get r and s' → choose a' ε-greedily → update Q(s,a) toward r + Q(s',a') → continue with (s,a) = (s',a'). The name: **S**tate, **A**ction, **R**eward, **S**tate, **A**ction.

**Q: Explain the main steps of Q-learning.**
Choose a ε-greedily → step, get r and s' → update Q(s,a) toward r + max Q(s',·) → repeat.

**Q: Which is on-policy and which off-policy? Why?**
SARSA is on-policy: its target uses the action it actually takes next, so it learns the value of its own ε-greedy behaviour. Q-learning is off-policy: its target uses the best action, whatever it does next, so it learns the optimal Q\* while behaving ε-greedily.

**Q: Why does Q-learning rise earlier?**
The max spreads good values backward right away, without waiting for the exploring agent to actually follow the good path. SARSA's target includes the random moves, so its values grow more slowly.

**Q: Why is Q-learning's curve spikier?**
The max always picks whichever action currently looks best, including ones that are overestimated by luck (maximisation bias). Small changes flip the greedy action and the success rate jumps. SARSA averages over the next action and is smoother.

**Q: Why does success level off around 0.7, not 0.82?**
Three reasons: constant α = 0.1 keeps Q fluctuating; each test uses only 300 episodes (±0.03 noise); and SARSA learns the best policy for an agent that still explores 10% of the time, which can differ from the best greedy policy.

**Q: What does ε do?**
Larger ε: more exploring, finds the goal sooner, but noisier. Smaller ε: more exploiting, learns more slowly. To end up optimal, ε should go to 0 over time while every action is still tried infinitely often (**GLIE**: Greedy in the Limit with Infinite Exploration).

**Q: What does α do?**
Larger α: learns faster but noisier, especially on slippery ice. Smaller α: stable but slow.

**Q: Why random tie-breaking?**
At the start all Q are 0. A plain `argmax` would always pick action 0 (LEFT), biasing exploration. Random ties spread the early choices.

**Q: What's the cliff-walking example?**
Next to a cliff, SARSA learns a safe path away from the edge because it accounts for its own random steps. Q-learning learns the shortest path along the edge, which is optimal if you never misstep, but it falls more often during training.

**Q: Why is the success rate measured with a greedy policy (ε = 0)?**
To measure what has been learned, without the random exploration moves.

### Cells 16–17: Task 4, offline Q-learning from random data

**What they do.** Cell 16 collects 1000 random episodes (7920 transitions), runs Q-learning over this fixed dataset for 10 epochs, and after each epoch computes the **true** value of the current greedy policy at the start. It then shows the true value grid of the final greedy policy. Cell 17 (our added line) shows max_a Q(s, a).

**Q: What is the behaviour policy?**
The policy that collected the data: uniform random. Q-learning learns the greedy (target) policy from it. That's why it's off-policy.

**Q: Is the random policy a good behaviour policy?**
Good for **coverage**: every action gets tried in every reachable square, which Q-learning needs. Poor for **efficiency**: only about 1.4% of episodes reach G, so there is little data near the goal. A better one covers all important (s, a) pairs and reaches the goal more often, e.g. ε-greedy around a decent policy, or a mix of expert and random data.

**Q: Why can you learn a good policy from random data?**
The Q-learning target max Q(s', ·) doesn't depend on what the random walker did next. As long as every (s, a) appears in the data, the updates move Q toward Q\*.

**Q: What is an epoch?**
One pass over the whole dataset (all 7920 transitions).

**Q: How do you get a policy from Q? What does "acting greedily" mean?**
π(s) = argmax_a Q(s, a): in each square, press the action with the highest Q. No randomness.

**Q: Is the learned policy optimal?**
Yes. Its true start value is 0.824 from epoch 5 on, which equals V\*(start). I verified this separately with value iteration on the true model (not in the notebook).

**Q: Why is max Q lower than the true values?**
Q is still underestimated: only 10 epochs with α = 0.1, starting from 0. But the ranking of the actions is already right, and the greedy policy only needs the ranking.

**Q: Why does the policy press UP in the top row?**
See 3.6: pushing into the wall means you can only slide sideways along it, never down into a hole.

**Q: Why DOWN and not RIGHT next to the goal?**
Both reach G with 1/3. DOWN's other outcomes are "stay" and "left to (3,1)"; RIGHT's include "up to (2,2)", which is further away. DOWN keeps you closer.

**Q: Why not 100% success?**
(1,2) has holes on both sides, so every action there has at least a 1/3 hole chance, and you sometimes slide through it. That costs the 18%.

**Q: What can go wrong with offline RL in general?**
Missing coverage. If an action was never tried in a square, its Q is just a guess, and the max may pick an overestimated, never-tried action (**distribution shift / extrapolation error**). Here the table is small and fully covered, so it works.

### Bigger-picture questions

**Q: Reward vs. return vs. value, one line each?**
Reward: +1 for stepping on G, else 0. Return: 1 if the episode reached G, else 0. Value: the probability of reaching G from a square.

**Q: How does this lab differ from Lab 2?**
Lab 2 had the model (we could solve equations and run value iteration). Here, apart from Task 1, the agent learns from experience only: model-free RL. Lab 2's reward was −1 per step; here it is +1 only at the goal.

**Q: What if the ice were not slippery?**
Moves become deterministic. The optimal policy would just walk a safe path to G and succeed 100% of the time.

**Q: What if γ < 1?**
Later successes count less, so the agent prefers quicker routes, even slightly riskier ones. Values are then no longer exactly probabilities.

**Q: What if the lake were 8×8?**
Many more squares and longer episodes; success is much rarer for a random walker, so learning takes far more episodes. TD's step-by-step updates help more there.

**Q: Prediction vs. control?**
Prediction: evaluate a fixed policy (learn V) – Tasks 1–2. Control: find the best policy (learn Q and act greedily) – Tasks 3–4.

**Q: Model-based vs. model-free?**
Model-based uses the transition probabilities (Task 1, and our value-iteration check). Model-free learns from samples only (MC, TD, SARSA, Q-learning).

---

## Part 5. Glossary

| Term | Plain meaning | In Lab 3 |
|---|---|---|
| Agent | The decision maker | The walker |
| Environment | The world reacting to actions | Slippery FrozenLake 4×4 |
| State s | Where you are | One of 16 squares (0–15) |
| Action a | What you choose | 0 LEFT, 1 DOWN, 2 RIGHT, 3 UP |
| Slippery | Random outcome of an action | 1/3 intended, 1/3 each sideways |
| Terminal state | Game over | Holes and G |
| Reward r | Score for one step | +1 onto G, else 0 |
| Episode | One complete game | Start until hole or G |
| Return G | Sum of rewards in one episode | 1 or 0 |
| γ (gamma) | How much later rewards count | 1 |
| Policy π | Rulebook: what to do on each square | Random, ε-greedy, greedy |
| Value V(s) | Average return from s | Probability of reaching G |
| Q-value Q(s,a) | Average return when pressing a in s first | Learned by SARSA / Q-learning |
| V\*, Q\* | Best possible values | V\*(start) = 0.824 |
| Bellman equation | Value here = reward now + average value next | Solved exactly in Task 1 |
| Prediction | Evaluating a fixed policy | Tasks 1–2 |
| Control | Finding the best policy | Tasks 3–4 |
| Monte Carlo (MC) | Learn from complete episodes' returns | Task 2 |
| First-visit | Only count a square's first visit per episode | Our MC |
| TD(0) | Update after every step toward r + V(s') | Task 2 |
| TD target / TD error | r + γV(s') / target − V(s) | Inside TD, SARSA, Q-learning |
| Bootstrapping | Updating a guess using another guess | TD, SARSA, Q-learning |
| Step size α | How far to move toward the target | Constant, 1/(1+N), 1/√(1+N) |
| Robbins–Monro | Σα = ∞, Σα² < ∞ → convergence | Decreasing schedules |
| MSE | Average squared error vs. the true values | Task 2 plots |
| ε-greedy | Best action, random with probability ε | ε = 0.1 |
| Greedy | Always the best action | Evaluation, final policy |
| Exploration / exploitation | Trying new things / using what you know | ε controls it |
| SARSA | On-policy TD control, target r + Q(s',a') | Task 3 |
| Q-learning | Off-policy TD control, target r + max Q(s',·) | Tasks 3–4 |
| On-policy | Learn about the policy you follow | SARSA |
| Off-policy | Learn about a different (target) policy than you follow | Q-learning |
| Behaviour policy | The policy that generates the data | Random walker (Task 4) |
| Target policy | The policy you are learning about | Greedy w.r.t. Q |
| Maximisation bias | max picks lucky overestimates | Q-learning's spiky curve |
| GLIE | Explore forever, but become greedy in the limit | Condition for convergence |
| Offline / batch RL | Learn from a fixed dataset, no interaction | Task 4 |
| Transition | One (s, a, r, s', done) record | 7920 in the dataset |
| Epoch | One pass over the dataset | 10 epochs |
| Coverage | Every (s, a) appears in the data | Random data has it |
| Distribution shift | Policy goes where the data has no examples | Danger of offline RL |
| Model-based / model-free | Uses the probabilities / only samples | Task 1 / Tasks 2–4 |

---

## Part 6. Cheat sheet

### The three words
- **Reward** = +1 onto G, else 0
- **Return** = 1 (reached G) or 0 (hole); random
- **Value** = probability of reaching G; not random

### Formulas
- Value: V^π(s) = E[G ∣ s] = Pr(reach G ∣ s) when γ = 1
- Exact: (I − Q)·v = r over non-terminal squares
- MC: V(s) = average of the returns from the first visit to s
- TD(0): V(s) ← V(s) + α[r + γV(s') − V(s)]
- SARSA: Q(s,a) ← Q(s,a) + α[r + γQ(s',a') − Q(s,a)]
- Q-learning: Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') − Q(s,a)]
- Greedy: π(s) = argmax_a Q(s,a)
- Robbins–Monro: Σα = ∞, Σα² < ∞

### Numbers
| | Value |
|---|---|
| Random policy V(start) | 0.014 |
| Random policy V(3,2) | 0.439 |
| TD error: const 0.2 / const 0.05 / 1/(1+N) / 1/√(1+N) | 2–5e-3 / 3–5e-4 / 5e-4 / 2–3e-4 |
| MC vs. TD (inverse, α₀ = 5) | both ≈ 1–1.5e-4 |
| SARSA / Q-learning | level off ≈ 0.7; Q-learning earlier (≈ 1000 vs. 2000 eps) |
| Offline data | 1000 episodes, 7920 transitions |
| Offline greedy policy V(start) | 0.824 from epoch 5 = optimal |
| max Q(start) | 0.654 (underestimate) |
| Settings | α = 0.1, ε = 0.1, γ = 1 |

### Which task does what
| Task | Question | Method | Needs the model? |
|---|---|---|---|
| 1 | How good is random walking? | Solve equations (exact) | Yes |
| 2 | Same, from experience | MC and TD(0) | No |
| 3 | What's the best way to walk? | SARSA and Q-learning | No |
| 4 | Same, from old random data only | Offline Q-learning | No |

### One-liners to say
- "With γ = 1 and a single +1 at the goal, the value of a square is the probability of reaching the goal from it."
- "MC waits for the end and uses the real return: unbiased but noisy. TD updates every step from its own guess: less noise, some bias."
- "SARSA learns about what it actually does, so it's on-policy. Q-learning learns about the best action, so it's off-policy."
- "Offline Q-learning works because the max in its target doesn't care what the random walker did next; it only needs coverage."
- "The optimal policy pushes into walls on purpose: then you can only slide along the wall, never into a hole."

### Traps
- Action order: **0 LEFT, 1 DOWN, 2 RIGHT, 3 UP**.
- Holes and G show value **0** (terminal), even though G is the best place to reach.
- Q-learning learns Q\*; the **policy** comes from the argmax afterwards.
- max Q being lower than the true values does **not** mean the policy is bad: the ranking is what matters.
- γ = 1 is fine **only** because every episode ends and returns are 0 or 1.
