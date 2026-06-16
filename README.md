# AI End-Semester Coding Assignment — HMM, A* Search, Reinforcement Learning

Three AI problems implemented from scratch in Python as part of the DA2403 end-semester coding assignment at IIT Madras (Prof. Arun Rajkumar).

---

## Problem 1 — Hidden Markov Models for Intrusion Detection

**Task:** Given sequences of system logs (failed logins, bytes sent, DNS queries), build an HMM to model normal vs anomalous network behaviour and score sequences by log-likelihood.

**What I did:**

- Encoded 3 continuous log features into discrete observations using binning: `failed_logins` → 4 bins, `bytes_sent` → 4 bins, `dns_queries` → 4 bins. Final encoding: `obs = f_bin * 9 + b_bin * 3 + d_bin` (64 possible symbols).
- Implemented a **3-state discrete HMM** (hidden states = Normal / Suspicious / Attack) with structured transition matrix and frequency-based emission matrix.
- Implemented the **Forward algorithm** with log-space computation to prevent underflow; used log-likelihood to score sequences for anomaly detection.
- Implemented **Baum-Welch (EM)** training with forward-backward passes and xi/gamma updates — explored it but found it introduced numerical instability without meaningful gains on this small dataset.
- Implemented the **Viterbi algorithm** with log-space dynamic programming for most-likely state sequence decoding.

**Models explored and compared:**

| Model | Mean Log-Likelihood | Std |
|---|---|---|
| 3-state HMM (structured init) | -27.6304 | 0.0023 |
| 5-state HMM | -27.631 | 0.0 |
| Quantile-based encoding | -27.631 | 0.0001 |
| Feature interaction encoding | -22.3089 | 5.2772 |
| Baum-Welch trained | -27.5907 | 0.2173 |

**Key finding:** Encoding quality mattered more than model complexity. Feature interaction encoding (ratio-based) produced the highest variance (good for detection) but was unstable. The structured 3-state HMM with binning was the most stable and reliable.

**Files:** `01-HiddenMarkovModels/src/hmm_core.py` (forward, backward, viterbi, baum_welch), `pipeline.py` (encoding + scoring), `dataset.py` (data loading)

---

## Problem 2 — A* Search for the 8-Puzzle

**Task:** Solve the 8-puzzle (3×3 sliding tile puzzle) using A* search. Find the minimum number of moves to reach the goal state.

**What I did:**

- Implemented **A* search** with a min-heap (Python `heapq`) tracking `f = g + h`, `g` (cost so far), and state. Tracks visited states with best known g-value to avoid re-expansion.
- Implemented and compared **4 heuristics**:

| Heuristic | Description |
|---|---|
| Manhattan distance | Sum of tile distances to goal position |
| Linear conflict | Manhattan + 2 per conflicting tile pair in same row/column |
| **Best: LC × 2** | Manhattan + 2 × linear conflicts (selected) |
| Corner tiles | Penalizes misplaced corner tiles |

- **Manhattan + 2×Linear Conflict** was selected as the final heuristic. It is **admissible** (never overestimates) and **consistent**, and expanded significantly fewer nodes than pure Manhattan on hard puzzles.

**Benchmark results (hard puzzle: `(7,2,4,5,0,6,8,3,1)`):**

| Heuristic | Nodes expanded | Cost |
|---|---|---|
| Manhattan | 283 | 20 |
| Linear conflict | 174 | 20 |
| **Best (LC×2)** | **166** | **20** |
| Corner tiles | 966 | 22 ❌ (inadmissible) |

**Files:** `02-Search/src/astar.py` (A* implementation), `heuristics.py` (all 4 heuristics + evaluate function), `puzzle.py` (state/neighbor/goal definitions)

---

## Problem 3 — Reinforcement Learning: Tic-Tac-Toe Agent

**Task:** Train a Q-learning agent to play Tic-Tac-Toe against different opponents (random, minimax, trained agent).

**What I did:**

- Implemented **Q-learning with function approximation** — instead of a full Q-table (too large), the agent uses a **feature-based linear Q-function**: `Q(s,a) = Σ w_f` for features f of (state, action).
- Designed **6 features** for `extract_features(state, action)`: bias, position type (center/corner/edge), win move flag, block move flag, empty cell count (game stage).
- Designed **reward function**: +10 for win, -10 for loss, +0.5 for center move, 0 otherwise.
- Implemented **epsilon-greedy exploration** with decaying schedule: `ε = max(0.05, 0.3 × 0.995^episode)` — starts exploratory, converges to greedy.
- Agent trained against RandomAgent, then evaluated against both RandomAgent and MinimaxOpponent.

**Key design decisions:**
- Linear function approximation over full Q-table: generalizes across unseen states.
- Decay schedule prevents premature convergence while ensuring eventual exploitation.
- Feature engineering (win/block detection) encodes domain knowledge directly into the agent.

**Files:** `03-ReinforcementLearning/src/agents.py` (QLearningAgent, RandomAgent), `design.py` (features, reward, epsilon schedule), `training.py` (training loop), `tictactoe.py` (game environment), `utils.py`

---

## How to Run

```bash
pip install -r requirements.txt

# Problem 1 — HMM
python 01-HiddenMarkovModels/src/run.py

# Problem 2 — A* Search
# (run via tests)
pytest 02-Search/tests/test_public.py -v

# Problem 3 — RL
pytest 03-ReinforcementLearning/tests/test_public.py -v
```

---

## File Structure

```
.
├── 01-HiddenMarkovModels/
│   ├── src/
│   │   ├── hmm_core.py     HMM class: forward, backward, viterbi, baum_welch
│   │   ├── pipeline.py     feature encoding, scoring pipeline
│   │   ├── dataset.py      data loading
│   │   └── run.py          entry point
│   └── tests/test_public.py
│
├── 02-Search/
│   ├── src/
│   │   ├── astar.py        A* with heapq, visited dict, goal check
│   │   ├── heuristics.py   manhattan, linear_conflict, corner, evaluate
│   │   └── puzzle.py       state, neighbors, goal definition
│   └── tests/test_public.py
│
├── 03-ReinforcementLearning/
│   ├── src/
│   │   ├── agents.py       QLearningAgent (feature-based), RandomAgent
│   │   ├── design.py       extract_features, reward_function, epsilon_schedule
│   │   ├── training.py     training loop
│   │   ├── tictactoe.py    game environment
│   │   ├── opponents.py    opponent implementations
│   │   └── utils.py        helpers
│   └── tests/test_public.py
│
├── report.txt              observations and findings per problem
├── requirements.txt
└── README.md
```

---

## Tech Stack

Python 3 · NumPy · heapq · collections.defaultdict
