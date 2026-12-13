# Kuhn Poker Strategy Lab · Improvement report

The original full-tree solver reproduced its saved result exactly. At an equal budget of 2.7 million visited states, the new CFR+ average reached 0.0000092484 exploitable net chips per hand. The reference average reached 0.00099883. Uniform-deal chance sampling took more time at this budget and averaged 0.00140796 across five seeds. All evaluations in these comparisons enumerate the complete Kuhn game.

The new decision analysis answers a different question. Given exactly what a player saw, what would each legal action earn against a specified bettor and continuation? In the included two-hand replay, the same Q opening bet loses two chips once and wins one chip once. Both decisions have exactly the same conditional values and local gap.

## Baseline findings

I tested the clean archive of commit `30b73db279d3e1ef9d8c7d8362272966c5a5497c`. Its README, notebook, tests, model, measurements and replay supplied the baseline contracts. The runs below used CPython 3.12.16 on macOS 13.4 arm64. The historical training report records Python 3.12.14.

| Historical observation | Fresh observation on the original code |
|---|---|
| Regression suite | All 27 tests passed. |
| Build-along lesson | 31 code cells, 33 Markdown cells, one embedded plot. Both fresh IPython runs passed, including keyboard input and quitting. |
| Documented training | Uniform initialization, 50,000 deterministic iterations, interval 10,000. The entire exported policy file was byte-identical. All fields of all six measurement rows matched exactly. |
| Exact evaluation | Independent 64 × 64 strategic-form calculation agreed on self-play, both best responses, NashConv and exploitability. The largest absolute discrepancy across four profiles was 2.22 × 10⁻¹⁶. Both LP bounds were −0.05555555555555555. |
| Information available to agents | The human chooser and policy sampler received only the actor's card and public history. The terminal rendered public bot actions. The optional display callback received the bot's full observation, including its private card. |

The original payoff and best-response implementations passed their independent checks. The original trainer's elapsed timer covered evaluation and saving as well as learning. Its history measured only the average policy. Its play exports omitted the optimizer and its hints displayed frequencies. These findings motivated the additions below. The existing 50,000-round model, historical reference-training report and four-hand replay remain the compatibility fixtures.

## Mathematical checks and implementation

**Game and information.** Independent chip accounting checks both players at all 30 terminal deal/history pairs. Twelve information sets each group two of the 24 decision states. The known card and complete public action sequence determine every earlier observation and own action, so the actor's own prefix reach is constant within an information set. The public bot-action callback now receives a `PublicTurn(player, history)` and the action. Code using the previous callback's private `card` field must use the completed-hand reveal for post-hand study.

**Reference CFR.** Each pass takes a behavioral snapshot, recurses into both children, and returns seat 1 utility. For actor *i*, the raw regret increment is chance reach × opponent reach × (actor action value − actor mixture value). The sign switches for seat 2. A strategy-sum increment is chance reach × own reach × action probability. Summing chance over compatible Kuhn deals gives a fixed 1/3 per card, which cancels in the normalized average. Tests cover nonzero regret with zero own reach and the opposite payoff perspectives. At `0:Q:pb` under uniform play the first aggregated regret is (−1/12, +1/12), and the first strategy-sum row is (1/12, 1/12).

**Variants.** The recursive traversal is shared and the three iteration schedules are explicit in `CFRTrainer.step`. The reference takes one simultaneous signed-regret pass over all six deals. CFR+ updates seat 1, recomputes the snapshot, then updates seat 2. Each seat accumulates all deal contributions before clipping stored regrets at zero. Its average uses the seat's pre-update strategy with weight max(round − delay, 0) in its own pass. Default delay is zero. In round one, seat 2 with Q facing a bet receives +1/6 call regret in CFR+, versus +1/12 in the simultaneous reference. The notebook derives the change in opponent reach. The timing of averaging follows the updating-player convention. [CFR+ paper](https://arxiv.org/abs/1407.5042) · [OpenSpiel implementation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/cfr.py)

**Chance sampling.** One iteration samples one of the six ordered deals uniformly with replacement. All actions are expanded, both seats use the same frozen profile, regrets remain signed, and averaging has unit round weight and no delay. The importance factor on the selected deal is (1/6)/(1/6) = 1 for both tables. A test enumerates all six possible single-deal increments and reproduces all 48 raw exact increments. On a fixed asymmetric profile, 6,000 seeded draws agree within five exact standard errors per entry, plus 10⁻¹² for arithmetic. Testing a frozen profile makes the unbiasedness claim checkable before adaptive learning and normalization enter the experiment. [Monte Carlo sampling for CFR](https://proceedings.neurips.cc/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html)

**Exact policy evaluation.** A best response uses one consistent action for each of its six private-card/public-history keys. With self-play value *v*, the unilateral gains are *b₀ − v* and *b₁ + v*, where each best-response value is in the responding player's own chips. Their sum is NashConv and half the sum is exploitability. The independent oracle directly prices the 4,096 pairs of pure plans using ranks, stakes and folds. It converts behavioral policies to distributions over plans, evaluates matrix products and checks both minimax inequalities with SciPy HiGHS. The constraints on the plans precede the averaging over hidden deals. The notebook's deliberate peeking example inflates a conditional legal value of 0 to +0.5 by selecting a different action after seeing J or K. The analytic equilibrium is used only for evaluation and examples. Three members of the equilibrium family pass the same value and exploitability tests. [Normal-form results](benchmarks/normal_form.json)

## Equal-work experiments

Each measurement counts entries to all dealt decision and terminal states, including zero-reach branches. Every deal costs nine visits. The chance root, strategy-table sweeps, evaluation and I/O contribute zero to this count. `perf_counter` measures the update loop separately from both exact policy evaluations. A second, untimed-for-comparison probe starts `tracemalloc` before constructing a trainer and takes the peak after 20 updates. It excludes evaluation and reports Python allocations. Each trainer stores 24 regret and 24 strategy-sum scalars. The sampler also carries the MT state. Process RSS and allocator overhead are outside the probe's scope.

Both presets use delay zero and sample seeds 7, 19, 41, 73 and 101. Each deterministic algorithm has a single trajectory per preset. Each JSON records every checkpoint, per-seed values, training and evaluation seconds, and descriptive min/max, mean and sample standard deviation. A deterministic row has null sample deviation. The presets share seeds and trajectories at overlapping budgets. Repeated executions were used only to verify reproducibility. [Fast measurements](benchmarks/comparison_fast.json) · [Long measurements](benchmarks/comparison_long.json)

| Budget in visits | Algorithm | Iterations per run | Average-policy exploitability | Current-policy exploitability | Training s | Evaluation s |
|---:|---|---:|---:|---:|---:|---:|
| 108,000 | Full-tree CFR | 2,000 | 0.005288 | 0.307225 | 0.203 | 0.113 |
| 108,000 | CFR+ | 1,000 | 0.00008737 | 0.019432 | 0.193 | 0.107 |
| 108,000 | Chance sampling, mean | 12,000 | 0.006293 | 0.285837 | 0.353 | 0.107 |
| 2,700,000 | Full-tree CFR | 50,000 | 0.00099883 | 0.199936 | 5.006 | 0.131 |
| 2,700,000 | CFR+ | 25,000 | 0.00000925 | 0.005837 | 4.951 | 0.109 |
| 2,700,000 | Chance sampling, mean | 300,000 | 0.00140796 | 0.230235 | 8.904 | 0.108 |

For the five sampled runs, final long-budget average-policy exploitability ranged from 0.00122385 to 0.00181884, with sample SD 0.00023550. The short-budget range was 0.00359652 to 0.00940688, with SD 0.00241853. At 108,000 visits two seeds beat the reference CFR average. At 2.7 million visits all five were more exploitable than the reference. The exported sampled policy is seed 7, the first configured seed.

CFR+ had the lowest average-policy exploitability at every measured positive budget. Its final current policy was about 0.00584, well above its average. The two deterministic trainers had similar wall times at matched visits on this machine. Sampling reduced cost per iteration, but required six times the reference's iteration count at equal work. Snapshot creation and table updates repeat on each draw. Even at the same visit budget, different algorithms pay different costs outside the tree walk. The 20-step traced peaks were 81,920 bytes for reference CFR, 112,758 for CFR+, and 77,868–78,470 for the sampler. These measurements concern this Python implementation on a six-deal game.

![Average and current policies, with the sampled seed range](benchmarks/learning_comparison.png)

## Decisions, hints and review

Each analysis accepts a single observation, an opponent policy and an own continuation. It reconstructs the compatible deals from the visible card. Each remaining rank has prior 1/2. Multiply that prior by the likelihood of each observed opponent action and normalize across ranks. For each legal action, force that action at every compatible deal and integrate the continuation payoff using the posterior. The sign and units refer to the acting player's net chips over the entire hand.

Past own choices are fixed. Positive own action likelihoods cancel from Bayes' rule. A zero-probability own move under the continuation is identified explicitly as a deliberate deviation. An opponent history with zero likelihood for both compatible ranks yields undefined beliefs, action values and gap. A superseded model file or the actual revealed opponent card cannot change the replay's analysis. Hints display the current model assumptions and replay reports use the embedded policy snapshot for both roles. An external opponent model and a different continuation can be selected in `analyze`.

At Q facing an equilibrium opening bet, the posterior is J 25%, K 75%. Fold and call are both worth −1. The fixture calls one third of the time. Against a uniform opening bettor, fold is worth −1 and call 0. A frequency, result, and conditional value answer different questions. For a replay group the mean chosen gap averages max(action EVs) − chosen EV over the observed decisions. It depends on the assumed future policies and the observed sample. A display tolerance of 0.01 chip identifies near ties. Whole-policy exploitability weights all deals and allows complete policy changes.

The new two-hand replay has opposite outcomes for the same Q bet. The local gap is 0.166664 chip in both cases. Swapping hidden cards preserves advice at all 12 information sets. Additional tests change the assumed continuation and verify that forcing one row in the whole tree changes its EV by the probability of reaching that row times the conditional EV difference. [Original replay](examples/sample_session.jsonl) · [Two-hand replay](examples/interrupted_session.jsonl)

## Checkpoints and lesson

The checkpoint format is versioned independently from playback policies. It records both raw tables, round and visit counts, action ordering, algorithm, delay, seed and complete RNG state where applicable. Those fields determine the next snapshot and averaging weight. Loading checks the schema, configuration, rows, finite values, signs, work count and RNG representation. A failed write leaves the preceding checkpoint usable. The writer flushes and fsyncs a same-directory temporary file before replacement. An interrupted in-memory pass cannot be saved or advanced. The CLI only checkpoints completed boundaries, including the starting boundary. Work after the most recent saved boundary can be replayed. Bitwise continuation was tested under the stated CPython environment.

The notebook adds a two-deal counterfactual calculation, signed versus clipped updates, a chance-sampled traversal, the connection from information-set regret to external regret, and matched-work current/average experiments. A second plot prices calling Q as the posterior changes. Exercises include worked solutions for an illegal hidden-card best response, own reach zero, clipping too early and double-counting chance. Project checks compare both raw tables after each of 31 rounds for CFR+ with delay and seeded sampling, in addition to the original reference-policy check. Decision equivalence covers every information set under three model pairs, including unreachable observations.

## Larger-game assessment

I deferred Leduc implementation. OpenSpiel's default two-player Leduc uses two copies of each rank, public chance between betting rounds, and raises with different amounts by round. Its source lists 936 information states in the default game. The present two-action Kuhn schema, 12 keys, six ordered deals and 64-plan response search encode this particular benchmark. An adapter for Leduc would need state-specific legal actions, explicit chance probabilities, information-state keys that retain recall, and a best response computed over information sets through the tree. Fixing the suit-isomorphism and action-mapping parameters would make the evaluated game reproducible. OpenSpiel exposes these contracts and an information-set best-response evaluator. This release's measurements all concern Kuhn. [Leduc environment](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/games/leduc_poker/leduc_poker.h) · [OpenSpiel evaluation](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/exploitability.py)

Three follow-ups would answer distinct questions. First, ablate clipping, alternating updates and linear averaging individually to learn which explains the CFR+ result here. Second, fit opponent betting frequencies to held-out sessions and examine how uncertainty in those frequencies changes close decisions. Third, validate a general adapter on Kuhn before measuring a tabular Leduc baseline with separate traversal and exact-response budgets. A neural experiment would need an approximation target, such as transfer to held-out information states, and a tabular comparison at matched cost.

## Validation commands and observed outcomes

These command blocks use `P` for the original checkout and `T` for temporary validation artifacts. The generated example session command was run against a new path. To reproduce it in an extracted distribution, choose an unused log path and compare the JSONL contents. Experiment timers are machine measurements. The reproduction checks compare numerical learning fields and saved optimizer state.

### Environment and original checkout

```bash
P="$PWD"
T=/tmp/kuhn-lab
PY="$T/env/bin/python"
W=/private/tmp/causal-lab-wheelhouse
BASE_PY="$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3.12"
mkdir -p "$T/baseline"
git archive HEAD | tar -x -C "$T/baseline"
"$BASE_PY" -m venv "$T/env"
"$PY" -m pip install --no-index --find-links "$W" nbformat ipython matplotlib matplotlib-inline scipy build setuptools wheel
"$PY" -m pip install --no-index --find-links "$W" ipykernel nbclient
(cd "$T/baseline" && "$PY" -m unittest discover -s tests -v)
(cd "$T/baseline" && IPYTHONDIR="$T/ipython" MPLCONFIGDIR="$T/mpl" "$PY" tools/validate_notebook.py)
(cd "$T/baseline" && "$PY" -m poker_lab train --iterations 50000 --report-every 10000 --output "$T/original-policy.json" --report "$T/original-history.json")
cmp poker_lab/data/kuhn_cfr.json "$T/original-policy.json"
"$PY" tools/check_reference.py "$T/original-policy.json" "$T/original-history.json"
cp tools/verify_normal_form.py "$T/baseline/tools/verify_normal_form.py"
(cd "$T/baseline" && "$PY" -m tools.verify_normal_form --lp)
```

The local wheel directory was an offline dependency source. On another machine the `lesson` and `verify` extras, plus `build`, supply the corresponding tools. The observed versions included IPython 9.19.1, nbformat 5.11.1, matplotlib 3.10.8, SciPy 1.17.0, nbclient 0.11.0 and ipykernel 7.4.0. The baseline suite passed in 1.983 s. The policy hash was `0e8414a135dd61ea418b8679cf95249d772e2c576e98f9008958010e70921fa1`. Original elapsed time was 5.759 s, including diagnostics and saving. A callback probe on deal (J, K) delivered player 1, card K and history `p` to the original display hook.

### Final source, notebook and exact oracle

```bash
"$PY" -m unittest discover -s tests -v
"$PY" -m tools.verify_normal_form --lp > benchmarks/normal_form.json
"$PY" -m tools.verify_normal_form --model examples/policies/cfr_plus.json --lp
"$PY" -m tools.verify_normal_form --model examples/policies/chance_seed7.json --lp
"$PY" -m poker_lab train --iterations 50000 --report-every 10000 --output "$T/final-policy.json" --report "$T/final-history.json"
"$PY" tools/check_reference.py "$T/final-policy.json" "$T/final-history.json"
IPYTHONDIR="$T/ipython" MPLCONFIGDIR="$T/mpl" JUPYTER_RUNTIME_DIR="$T/jupyter" "$PY" tools/validate_notebook.py --write-outputs --kernel
```

All 55 tests passed. They include a real POSIX SIGINT during seeded training, exact continuation after restart, a simulated failed atomic replacement, incompatible checkpoints and both seats in interactive play. The final reference export and all six historical metric rows matched exactly. Across the two new policy exports the maximum model discrepancy from strategic form was 1.05 × 10⁻¹⁶ or less.

In each of project and standalone modes, all 39 code cells, 41 Markdown cells, two embedded plots and keyboard checks were verified by the IPython validator. All 39 code cells also executed in each of two fresh Jupyter kernels. The initial sandboxed kernel launch failed at loopback socket binding. The authorized local-kernel run completed. A separate standalone run executed the code cells with `python -I -S`, without site packages or matplotlib. Both charts were visually inspected. These checks cover execution and keyboard callbacks. A browser notebook UI was outside the validation scope. [Notebook execution record](benchmarks/notebook_validation.json)

### Comparisons, trained policies, resume and replays

```bash
"$PY" -m poker_lab compare --config fast --output benchmarks/comparison_fast.json
"$PY" -m poker_lab compare --config long --output benchmarks/comparison_long.json
MPLBACKEND=Agg MPLCONFIGDIR="$T/mpl" "$PY" tools/plot_comparison.py benchmarks/comparison_long.json benchmarks/learning_comparison.png
"$PY" -m poker_lab train --algorithm cfr_plus --iterations 25000 --report-every 5000 --output examples/policies/cfr_plus.json --report "$T/plus-long.json"
"$PY" -m poker_lab train --algorithm chance_sampling --seed 7 --iterations 12000 --report-every 4000 --checkpoint examples/checkpoints/chance_seed7_12000.json --output "$T/sample-fast.json" --report "$T/sample-fresh.json"
"$PY" -m poker_lab resume examples/checkpoints/chance_seed7_12000.json --iterations 288000 --report-every 96000 --checkpoint "$T/resumed.ckpt" --output examples/policies/chance_seed7.json --report "$T/sample-resumed.json"
"$PY" -m poker_lab train --algorithm chance_sampling --seed 7 --iterations 300000 --report-every 100000 --output "$T/continuous.json" --report "$T/continuous-report.json" --checkpoint "$T/continuous.ckpt"
cmp "$T/resumed.ckpt" "$T/continuous.ckpt"
cmp examples/policies/chance_seed7.json "$T/continuous.json"
"$PY" -m poker_lab strategy --checkpoint examples/checkpoints/chance_seed7_12000.json
"$PY" -m poker_lab analyze --card Q --history b --opponent equilibrium --continuation uniform
printf '?\nb\nb\nq\n' | "$PY" -m poker_lab play --model examples/policies/cfr_plus.json --seat first --hands 8 --seed 11 --log examples/interrupted_session.jsonl
"$PY" -m poker_lab replay examples/interrupted_session.jsonl
"$PY" -m poker_lab replay examples/sample_session.jsonl
```

Both presets were run twice, initially with the same JSON budgets supplied as file paths. All learning metrics and work counts matched on repeat at every checkpoint. The three distributed policies' metrics match their long-budget rows. The seeded 12,000 + 288,000 iteration checkpoint was byte-identical to the uninterrupted 300,000 iteration checkpoint, SHA-256 `62f67d0cdb33fb85d9e1123bf00dd7eb7af31866030ed96f20636352d69d2a45`. The resumed and uninterrupted policy files were also identical. Unit tests additionally split full-tree CFR, delayed CFR+ and seeded chance sampling at rounds 0, 13 and 44 of 61. The two example replays yielded two and four completed hands, respectively. Quit and EOF both preserved completed hands.

### Source ZIP, package build and clean installation

The following is the final release check. The ZIP has 45 files. Its fixed inventory includes all source and tests, the standalone notebook, project and build metadata, six benchmark artifacts, two presets, three trained policies, two replays and the sample checkpoint. A member-by-member check compared the archive to the working tree. The archive contains no Git database, environment, caches, credentials or generated build trees.

```bash
"$PY" tools/package_lab.py
"$PY" -m zipfile -t dist/kuhn-poker-cfr-lab.zip
"$PY" -m zipfile -e dist/kuhn-poker-cfr-lab.zip "$T/release-final"
U="$T/release-final/kuhn-poker-cfr"
(cd "$U" && "$PY" -m unittest discover -s tests -v)
(cd "$U" && "$PY" -m tools.verify_normal_form --lp)
(cd "$U" && "$PY" tools/check_reference.py "$T/final-policy.json" "$T/final-history.json")
(cd "$U" && PIP_NO_INDEX=1 PIP_FIND_LINKS="$W" "$PY" -m build --outdir "$T/release-dist")
"$BASE_PY" -m venv "$T/release-env"
V="$T/release-env/bin"
"$V/python" -m pip install --no-index --no-deps "$T/release-dist/poker_strategy_lab-0.2.0-py3-none-any.whl"
"$V/python" -m pip check
mkdir -p "$T/release-smoke"
cd "$T/release-smoke"
"$V/poker-lab" --help
"$V/poker-lab" evaluate
"$V/poker-lab" strategy
"$V/poker-lab" analyze --card Q --history b --opponent equilibrium
"$V/poker-lab" train --algorithm chance_sampling --seed 7 --iterations 50 --checkpoint wheel.ckpt --output wheel.json --report wheel-fresh.json
"$V/poker-lab" resume wheel.ckpt --iterations 30 --output wheel.json --report wheel-resumed.json
"$V/poker-lab" strategy --checkpoint wheel.ckpt
printf '?\nb\nq\n' | "$V/poker-lab" play --seat first --model wheel.json --seed 11 --hands 3 --log wheel-session.jsonl
"$V/poker-lab" replay wheel-session.jsonl
"$V/poker-lab" compare --config fast --output installed-fast.json
cd "$P"
```

The extracted suite passed all 55 tests. The build produced an sdist and a wheel from that sdist. The installed entry point ran outside the checkout with the standard-library runtime and passed `pip check`. The installed sampler continued from 50 to 80 rounds. The hint/quit session preserved one complete hand and the replay recovered its decision group. All seven installed fast runs reproduced the saved metrics and work counts across all 35 snapshots. The build and installation were also exercised in a preliminary extraction under `$T/unpacked`.

The numerical comparison uses the recorded budgets and seeds. Wall-clock timings are excluded from this equality check.

```bash
"$PY" - "$T/release-smoke/installed-fast.json" <<'PY'
import json, sys
from pathlib import Path
saved = json.loads(Path("benchmarks/comparison_fast.json").read_text())
actual = json.loads(Path(sys.argv[1]).read_text())
assert actual["config"] == saved["config"]
assert len(actual["runs"]) == len(saved["runs"]) == 7
for run, ref in zip(actual["runs"], saved["runs"]):
    assert run["config"] == ref["config"]
    assert len(run["history"]) == len(ref["history"]) == 5
    for row, expected in zip(run["history"], ref["history"]):
        assert all(row[k] == v for k, v in expected.items()
                   if k not in ("training_seconds", "evaluation_seconds"))
PY
```

For the extra plain-Python lesson check, the notebook was copied by itself into an empty directory. This reproduces that check without a Jupyter installation.

```bash
mkdir -p "$T/plain"
cp Build_Poker_AI_Step_by_Step.ipynb "$T/plain/"
(cd "$T/plain" && "$PY" -I -S - <<'PY'
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
cells = json.loads(Path("Build_Poker_AI_Step_by_Step.ipynb").read_text())["cells"]
namespace = {"__name__": "__main__"}
with redirect_stdout(StringIO()) as out:
    for cell in cells:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
assert "Plot skipped" in out.getvalue() and "Standalone notebook:" in out.getvalue()
PY
)
```
