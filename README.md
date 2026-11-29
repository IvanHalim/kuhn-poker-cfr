# Poker Strategy Lab

A guided notebook and runnable application for studying game AI through **Kuhn
poker**. Build the rules and agents step by step, train a strategy with
counterfactual regret minimization (CFR), play against it, and review its decisions.

The learning path is `Build_Poker_AI_Step_by_Step.ipynb`: 33 explanation cells and
31 runnable code cells, with saved outputs, exercises, a learning-curve plot, and
an optional interactive game. It implements the essential logic inside the
notebook. The companion terminal application provides the organized, tested form.

This version uses **tabular CFR**. The terminal application includes a trained
policy and has no third-party runtime dependencies. A graphical trainer, Leduc
poker, and neural agents are later extension milestones.

## Learn step by step

1. Open `Build_Poker_AI_Step_by_Step.ipynb` in your Jupyter-compatible editor.
2. Select a Python 3.10+ environment and execute cells with **Shift+Enter**.
3. Pause at the prediction questions before running the checks.
4. Use **Restart Kernel and Run All** to reproduce the full lesson.

The notebook works on its own, including the game and learning code. When run
inside this project it also checks agreement with the companion application's
rules, training, model format, and replay format. Its default run does not block
for keyboard input; set `PLAY_INTERACTIVELY = True` in the marked cell to play.

The final export writes a model, a demo replay, and training measurements under
`notebook_output`. Those three generated files are overwritten on re-execution.
The notebook requires a notebook runner; matplotlib is optional for the plot.
Its numerical results remain available without matplotlib.

## Run the terminal application

Requires Python **3.10 or newer**. Extract the archive and open a terminal in the
`poker_strategy_lab` folder, alongside this README.

```bash
python -m poker_lab play
```

On macOS/Linux use `python3` if needed. On Windows, `py` can replace `python`.
No API key, GPU, package installation, or model download is required.

You will play 10 hands against the bundled policy, alternating seats. Enter `p`
to check/fold, `b` to bet/call, `?` for a strategy hint, or `q` to end the session.
Full action names are also accepted. Completed hands are saved automatically.

## Commands

```bash
# Inspect the bundled agent's exact performance.
python -m poker_lab evaluate

# Show its action frequencies at all 12 information sets.
python -m poker_lab strategy

# Train a fresh policy; these explicitly selected output files are overwritten.
python -m poker_lab train --iterations 20000

# Play against your newly trained policy.
python -m poker_lab play --model models/kuhn_custom.json

# Use reproducible randomness and choose a replay filename that does not exist.
python -m poker_lab play --hands 20 --seed 42 --log replays/my_session.jsonl

# Review the session above, or inspect the included simulated example.
python -m poker_lab replay replays/my_session.jsonl
python -m poker_lab replay examples/sample_session.jsonl

# Run the regression suite.
python -m unittest discover -s tests -v

# See command options.
python -m poker_lab --help
```

To evaluate a custom policy, pass `--model models/kuhn_custom.json` to `evaluate`
or `strategy`. Training uses deterministic full-tree traversal, so it does not
need a random seed. Saved model files contain the **average policy**, not the
optimizer state: each CLI `train` invocation starts a fresh training run.

## Kuhn poker rules

There are three cards: J, Q, K, with K highest. Each player antes 1 chip and
receives one distinct private card. The third card is unused.

- Seat 1 can check or bet 1 chip.
- After a check, seat 2 can check or bet 1 chip.
- Facing a bet, the other player can fold or call 1 chip. There are no raises.
- Two checks or a called bet lead to a showdown. The higher card wins.
- A fold wins the opponent's ante: net +1/-1. A called bet wins or loses 2 chips.

For learning, the application reveals both cards after every completed hand,
including folds. Agents receive only their own card and the public action history
while playing. Saved replay files contain the full completed deals.

## What the numbers mean

| Metric | Meaning |
|---|---|
| `self_play_first_seat_chips` | Seat 1's expected net chips when both seats use the policy |
| `equilibrium_first_seat_chips` | Kuhn poker's equilibrium value, -1/18, about -0.055556 |
| `best_response_first_seat_chips` | Seat 1's value when it chooses a best response to the fixed opponent |
| `best_response_second_seat_chips` | Seat 2's value when it chooses a best response to the fixed opponent |
| `nash_conv_chips` | Sum of both players' possible gains from unilaterally changing strategy |
| `exploitability_chips` | NashConv / 2; lower is better and an equilibrium has zero |
| `vs_uniform_*_seat_chips` | Net value against an agent choosing each legal action with 50% probability |

These results enumerate all six deals; they are **exact expectations for the
given policy**, not estimates from a small set of played hands. Best responses
must use one consistent action per information set, even when the opponent's
hidden card differs. The evaluator enumerates all 64 pure policies for each seat.

Kuhn has a first-seat disadvantage, so a negative seat-1 self-play value near
-1/18 is expected. A good self-play value alone does not prove low exploitability.
Winning against a uniform agent also does not establish robustness against
stronger opponents.

Hints and replays display reference action frequencies. Choosing an action with
low frequency is not automatically a mistake, and losing a hand is not evidence
of a bad decision. Decision-level expected-loss analysis is a future feature.

## Included baseline

`poker_lab/data/kuhn_cfr.json` was trained from uniform initialization for 50,000
iterations by the included code. It was not copied from the analytic equilibrium
fixture. The training history is in `benchmarks/reference_training.json`.

The resulting exploitability is approximately **0.000999 net chips per hand**,
compared with **0.458333** for the uniform policy. Its first-seat self-play value
is approximately **-0.055556**. Re-run `evaluate` for the full-precision results.

Training elapsed time in the report describes this particular execution machine;
it is not a performance promise for your computer.

## Read the code in this order

| File | Purpose |
|---|---|
| `Build_Poker_AI_Step_by_Step.ipynb` | Main learning path: explanations, implementation, checks, and app development |
| `poker_lab/game.py` | Rules, immutable states, and player observations |
| `poker_lab/strategy.py` | Information-set policies, probability validation, model files |
| `poker_lab/cfr.py` | Regret matching and full-tree training |
| `poker_lab/evaluation.py` | Expected payoffs and exact best-response evaluation |
| `poker_lab/session.py` | Play callbacks, replay validation, and information boundaries |
| `poker_lab/__main__.py` | Terminal commands and user interaction |
| `tests/` | Rules, equilibrium, convergence, replay and CLI tests |
| `tools/validate_notebook.py` | Reproduce notebook execution and compatibility checks in fresh IPython processes |

In `cfr.py`, each iteration freezes the current policies, traverses all deals,
then updates regrets together. Regret updates use opponent reach and chance;
average-strategy updates use the acting player's own reach. This keeps the
learning logic separate from play and presentation.

`Strategy.equilibrium()` supplies an analytic fixture for checking evaluation.
It is not called by the trainer. Different equilibrium action frequencies can
be valid, so tests compare value and exploitability rather than requiring the
learned policy to match that one fixture.

## Reference repositories

| Repository | Best use |
|---|---|
| [Google DeepMind OpenSpiel](https://github.com/google-deepmind/open_spiel) | Main reference for game environments, CFR, neural methods and evaluation |
| [OpenSpiel Kuhn CFR example](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/examples/kuhn_poker_cfr.py) | A small entry point into the framework |
| [RLCard](https://github.com/datamllab/rlcard) | Card-game environments and training examples; useful when moving to Leduc |
| [RLCard Leduc CFR example](https://github.com/datamllab/rlcard/blob/master/examples/run_cfr.py) | An end-to-end Leduc experiment to study next |
| [Eric Steinberger's Deep-CFR](https://github.com/EricSteinberger/Deep-CFR) | Research reference for Deep CFR and Single Deep CFR |

The Deep-CFR repository's setup instructions specify an old PyTorch 0.4.1 stack.
Treat it as an algorithm/research reference and assess its dependencies before
trying to run it in a current environment. Upstream repositories were inspected
as references; their installations were not tested as part of this starter.

Further reading:

- [OpenSpiel introduction](https://openspiel.readthedocs.io/en/latest/intro.html)
- [OpenSpiel algorithms and evaluation](https://openspiel.readthedocs.io/en/latest/algorithms.html)
- [Deep Counterfactual Regret Minimization, ICML 2019](https://proceedings.mlr.press/v97/brown19b.html)

This starter is an original implementation; it does not vendor upstream source.
The references above retain their own licenses. Choose a license for your project
before publishing it as an open-source repository.

## Next milestones

1. **Understand and reproduce this baseline.** Explain why the observation must
   exclude the opponent card, why a best response cannot choose independently
   for each deal, and why the average policy is evaluated.
2. **Build the trainer interface.** Add a hand-history view, action-frequency
   display, and experiment comparisons around the tested core.
3. **Move to Leduc through OpenSpiel.** Add a game/agent adapter instead of
   attempting to extend Kuhn's hard-coded rules and brute-force evaluator.
4. **Compare a neural agent.** Study Deep CFR or Neural Fictitious Self-Play and
   report exploitability, training budget, memory and inference latency. Keep
   the classical baseline even if the neural approach performs worse.
5. **Add explanations only after decision analysis exists.** An optional LLM
   coach should explain verified policy/value results and be evaluated for
   factual consistency. This version makes no LLM calls.

## Validation and scope

The included 27 tests pass on Python 3.12.14 on Linux. They cover independent chip
accounting for every deal/terminal history, information-set boundaries, analytic
equilibrium value, known uniform-policy exploitability, CFR convergence, model
validation, replay integrity, interrupted sessions, and terminal commands.

All 31 notebook code cells also execute successfully in fresh IPython processes,
both alongside the package and from a separate directory without it. Additional
checks exercise keyboard input, hints, invalid input, both player seats, and
quitting. The notebook format is validated with nbformat. These checks do not
test a browser UI or Jupyter's kernel transport; this execution environment blocks
local kernel socket connections. See `benchmarks/notebook_validation.json`.

With nbformat and IPython installed (normally part of a Jupyter environment), run:

```bash
python tools/validate_notebook.py
# Also refresh the notebook's saved outputs:
python tools/validate_notebook.py --write-outputs
```

The standard-library code targets Python 3.10+; Windows and macOS were not run
in this environment. This is a learning baseline for a small game, not a completed
Leduc/Texas Hold'em solver or a neural-network product.
