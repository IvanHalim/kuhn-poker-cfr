# Poker Strategy Lab

Build a poker solver you can check by hand. The notebook goes from chip accounting to regret matching, three CFR trainers and a playable game. The terminal application lets you inspect the learning tables, price a decision with hidden cards, and revisit the same observation after a hand. Kuhn poker is small enough to evaluate every policy exactly.

## Start here

From the extracted project directory, use Python **3.10 or newer**. The terminal application uses the standard library. Its bundled policy was trained for 50,000 full-tree CFR iterations.

```bash
python -m poker_lab play
python -m poker_lab analyze --card Q --history b --opponent equilibrium
python -m poker_lab replay examples/interrupted_session.jsonl
```

During play, enter `p` to check or fold, `b` to bet or call, `?` for a hint, or `q` to stop. The default alternates seats for ten hands. A new JSONL replay saves each completed hand, including folds. For a reproducible game use `play --hands 10 --seed 42 --log replays/practice.jsonl` with a new filename.

Open the notebook in a Python notebook editor and use **Restart Kernel and Run All**. Its 39 code cells implement the lesson inline. It runs when copied away from the project. Interactive play is opt-in through `PLAY_INTERACTIVELY`. The export cell writes a policy, a session and a learning curve to `notebook_output/`. Beside the package, it also compares the implementations. [Build Poker AI Step by Step](Build_Poker_AI_Step_by_Step.ipynb)

For an installed terminal command or the optional lesson and verification dependencies, use a virtual environment.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell uses .venv\Scripts\Activate.ps1
python -m pip install .
poker-lab evaluate
# For the notebook, plots, Jupyter kernel checks and SciPy LP
python -m pip install '.[lesson,verify]'
```

## Rules and information

Each player antes one chip and gets a distinct card from J, Q, K. Seat 1 checks or bets one chip. After a check, seat 2 checks or bets. Facing a bet, a player folds or calls. Two checks and called bets go to showdown, where the higher card wins. The winner nets one chip after two checks and two after a call. When a bet induces a fold, the bettor recovers their own bet and wins the opponent's ante. Both seats' net chips sum to zero.

An observation contains the actor, their card, and the public history. A key such as `0:Q:pb` means seat 1 holds Q, checked, and faces seat 2's bet. The terminal displays seats 1 and 2, while stored seat IDs are 0 and 1. Remembering the card and full action sequence gives perfect recall. Six ordered deals and four public decision histories make 24 dealt decision states, grouped into 12 information sets. Each set contains two compatible hidden cards.

## Why CFR works

At an information set, compare each action with the value of following the current mixture. Sum the differences over compatible deals, weighted by chance and the opponent's probability of getting there. This teaches a player how to act even after an earlier move they currently avoid. Regret matching puts the next round's probability on positive accumulated regrets, in proportion to their size, and falls back to uniform if both are nonpositive.

In a perfect-recall game, a player's regret for switching to a complete alternative plan is bounded by the sum of positive counterfactual regrets across information sets, taking the largest action regret at each set. Sublinear growth of cumulative regret yields vanishing regret per round. In two-player zero-sum self-play the players' average regrets bound the best-response gains against their average strategies. To recover a behavioral average, weight each row by the actor's own reach. A round in which the actor never checks contributes zero to their average response after checking. The notebook works both hidden deals of `0:Q:pb` through the calculation. [Original CFR paper](https://papers.nips.cc/paper_files/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html)

## Compare the updates

All three algorithms start from zero tables. Traversal returns seat 1's net payoff and converts the advantage to the actor's perspective before accumulating regrets. A pass freezes every policy row. A visit counts each entry to a dealt decision or terminal, including zero-reach branches. The chance root is excluded. There are nine visits per dealt tree.

| CLI algorithm | One iteration and regret rule | Strategy sums | Visits |
|---|---|---|---:|
| `full_tree_cfr` | One pass over six deals with probability 1/6 each. Both seats update simultaneously with signed regrets. | Pre-update row × own reach × deal probability, weight 1 | 54 |
| `cfr_plus` | Two full passes, seat 1 then seat 2. Sum the updating seat's deltas across deals, add to stored regret, clip at zero, then take a new snapshot. | Each updating seat's pre-update row once per round, own reach and chance weighted, times `max(t - delay, 0)`. Rounds start at 1. Default delay 0. | 108 |
| `chance_sampling` | Draw one uniform ordered deal with replacement. Traverse both actions at every decision. Update both seats simultaneously with signed regrets. | Same raw increment as reference CFR with deal weight `p/q = (1/6)/(1/6) = 1`, unit round weight. Other deals contribute zero. | 9 |

The constant deal mass per private card cancels when exact strategy sums are normalized. For the sampled trainer both the raw regret and raw average increments have the exact full-tree increments as their expectation at a **frozen** profile. Adaptation and normalization can produce different learned policies across runs. A row with zero average mass displays uniform play. The CFR+ implementation uses updating-player averaging, with an optional delay. [CFR+ paper](https://arxiv.org/abs/1407.5042) · [OpenSpiel CFR implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/cfr.py) · [Sampling and CFR](https://proceedings.neurips.cc/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html)

```bash
python -m poker_lab compare --config fast --output reports/fast.json
python -m poker_lab compare --config long --output reports/long.json
python tools/plot_comparison.py reports/long.json reports/learning.png
```

Both presets ship with the installed package. A custom JSON path also works. The fast preset tops out at 108,000 visits, the long preset at 2,700,000. Both use one run per deterministic trainer and five specified seeds for chance sampling. Reports contain every run, exact current and average evaluations, cumulative training and evaluation seconds, a separately measured memory probe, and per-budget summaries. In the long run, average-policy exploitability reached **0.000999** for reference CFR, **0.00000925** for CFR+, and a five-seed mean of **0.001408** for chance sampling. See the report for seed ranges, timing and limitations. [Improvement report](IMPROVEMENT_REPORT.md)

![Exact exploitability of average and current policies over matched state visits](benchmarks/learning_comparison.png)

## Train, inspect and resume

```bash
python -m poker_lab train --algorithm cfr_plus --averaging-delay 10 --iterations 1000 --report-every 250 --checkpoint models/plus.ckpt.json --output models/plus.json --report reports/fresh.json
python -m poker_lab strategy --checkpoint models/plus.ckpt.json
python -m poker_lab resume models/plus.ckpt.json --iterations 4000 --report-every 1000 --output models/plus.json --report reports/resumed.json
python -m poker_lab evaluate --model models/plus.json
python -m poker_lab strategy --model models/plus.json
python -m poker_lab play --model models/plus.json
```

`train` always starts fresh. `resume` restores the stored algorithm, delay, sums, iteration, traversal count and RNG state. Its iteration count is **additional**. The example ends at round 5,000. Reports record the mode and start/end counts. The unprefixed performance fields in each history row describe the average policy. The `current_` fields describe the next regret-matched profile after the update. Timers restart with the invocation, and work counts continue across resumes.

A version 1 **policy export** stores the average behavioral probabilities in fixed action order `[p, b]`. Use it for play, analysis and exact evaluation. A separate version 1 **trainer checkpoint** stores both cumulative tables, configuration and complete sampling RNG state. The version binds the update and averaging conventions. At the start and each report boundary, a requested checkpoint is flushed to a temporary file and atomically replaced. An interrupted invocation can restart at the latest saved boundary. Resume updates its source by default. Supply a different `--checkpoint` to branch the experiment. Use separate output paths for different runs you want to keep.

The example below continues a supplied sampled run without overwriting the example checkpoint. A fixed integer seed on a fresh sampled run makes the draw sequence reproducible in the same Python environment.

```bash
python -m poker_lab resume examples/checkpoints/chance_seed7_12000.json --iterations 500 --checkpoint models/branch.ckpt.json --output models/branch.json --report reports/branch.json
```

## Investigate a decision

```bash
python -m poker_lab analyze --card Q --history b --opponent equilibrium
python -m poker_lab analyze --card Q --history b --opponent uniform --continuation equilibrium
python -m poker_lab analyze --card Q --history pb --opponent examples/policies/chance_seed7.json
python -m poker_lab replay examples/sample_session.jsonl
```

`--opponent` governs observed opponent moves and future opponent play. `--continuation` governs the actor's later choices and the displayed reference frequencies. It defaults to the opponent profile. Each accepts `bundled`, `uniform`, `equilibrium` or a saved policy path. Use `-` for an empty public history. A play hint uses the loaded profile for both roles. A replay uses the policy captured in its own header.

With Q facing a bet, the hidden ranks J and K start equally likely. The equilibrium bettor opens J one third of the time and K every time. Conditional on a bet, their probabilities are 1/4 and 3/4. Folding nets −1. Calling nets (1/4)(+2) + (3/4)(−2) = −1. A call can lose two chips on the actual hand and still tie folding at decision time. Against a uniform bettor the posterior is 1/2, 1/2. Calling is worth 0 and folding is worth −1. Opponent assumptions change the answer.

Advice fixes the actor's own earlier choices. If that earlier move has zero reference probability, the display identifies the deviation. If every compatible hidden card gives the opponent's observed actions zero probability, both the posterior and values are undefined. The display marks differences within 0.01 chip as near ties. Exact indifference uses a numerical tolerance of 1e−12. Replay groups report observed action counts, both action EVs and the mean of **best local value minus chosen value**. A group describes the hands in that session under the saved assumptions. Whole-policy exploitability allows both seats a complete unilateral change of policy and averages over all deals.

## Exact evaluation and validation

For a fixed policy pair, the evaluator enumerates all six deals and every action branch. A best response selects a single action at each of its six information sets. Enumerating all 64 pure plans per seat enforces that restriction. For self-play value `v` and best-response values `b0, b1`, the two possible improvements are `b0 − v` and `b1 + v`. Their sum is NashConv. Exploitability is NashConv/2, in net chips per hand. The evaluator also reports expected winnings against uniform play in each seat. The uniform policy's exploitability is 11/24. Analytic equilibria have seat 1 value −1/18 and zero exploitability. The trained policy and analytic fixture have separate origins.

```bash
python -m unittest discover -s tests -v
python tools/validate_notebook.py --kernel
python -m tools.verify_normal_form --lp
python -m poker_lab train --iterations 50000 --report-every 10000 --output models/reference.json --report reports/reference.json
python tools/check_reference.py models/reference.json reports/reference.json
python tools/package_lab.py
```

The notebook validator uses fresh directories and IPython processes for project and standalone execution, including keyboard tests. `--kernel` adds two real Jupyter Run All checks. `--write-outputs` refreshes the notebook after successful validation. The independent normal-form check constructs a 64 × 64 payoff matrix directly from rank comparisons, stakes and pure plans. With SciPy it solves both players' minimax LPs. The historical 50,000-round byte check was reproduced on CPython 3.12.16. The ZIP builder collects the source distribution into `dist/kuhn-poker-cfr-lab.zip`.

| Read in this order | Purpose |
|---|---|
| `poker_lab/game.py`, `strategy.py` | Immutable game states, private observations and validated policies |
| `poker_lab/cfr.py` | Frozen traversals, reach weights and the three update schedules |
| `poker_lab/evaluation.py`, `decision.py` | Whole-policy best responses and conditional action values |
| `poker_lab/checkpoint.py`, `experiments.py` | Resume, work accounting and benchmark measurements |
| `poker_lab/session.py`, `__main__.py` | Play, hints, saved-session validation and terminal commands |
| `benchmarks/`, `examples/`, `tests/` | Measured results, playable exports, replay fixtures and regression checks |

The implementation targets two-player Kuhn. The larger-game assessment explains the changes in chance, legal actions, information sets and best response needed for an OpenSpiel Leduc adapter. [Assessment and remaining work](IMPROVEMENT_REPORT.md#larger-game-assessment)
