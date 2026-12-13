"""Exact learning curves with separately timed training and evaluation."""

from dataclasses import asdict
import gc
import json
from pathlib import Path
import platform
from statistics import mean, stdev
from time import perf_counter
import tracemalloc

from .cfr import ALGORITHMS, CFRTrainer, TrainingConfig
from .evaluation import evaluate


def learning_curve(trainer, checkpoints):
    """Yield metrics at absolute iteration counts, including the starting profile."""
    start = trainer.iterations
    checkpoints = sorted(set(checkpoints) | {start})
    if checkpoints[0] < start:
        raise ValueError("A learning checkpoint precedes the starting iteration.")
    train_seconds = evaluation_seconds = 0.0
    for target in checkpoints:
        if target > trainer.iterations:
            began = perf_counter()
            for _ in range(target - trainer.iterations):
                trainer.step()
            train_seconds += perf_counter() - began
        began = perf_counter()
        average = evaluate(trainer.average_strategy())
        current = evaluate(trainer.current_strategy())
        evaluation_seconds += perf_counter() - began
        yield {"iterations": target, **average,
               "current_exploitability_chips": current["exploitability_chips"],
               "current_self_play_first_seat_chips": current["self_play_first_seat_chips"],
               "state_visits": trainer.state_visits, "training_seconds": train_seconds,
               "evaluation_seconds": evaluation_seconds}


def memory_probe(config):
    """Peak Python allocations during construction and 20 steps in a separate run."""
    gc.collect()
    tracemalloc.start()
    try:
        trainer = CFRTrainer(config)
        for _ in range(20):
            trainer.step()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def compare(config_path: Path) -> dict:
    spec = json.loads(config_path.read_text(encoding="utf-8"))
    budgets, seeds = spec["state_visit_budgets"], spec["sample_seeds"]
    if (not isinstance(budgets, list) or not budgets
            or any(type(b) is not int or b <= 0 for b in budgets)
            or sorted(set(budgets)) != budgets):
        raise ValueError("State visit budgets must be positive, distinct and increasing.")
    if (not isinstance(seeds, list) or len(seeds) < 2 or any(type(s) is not int for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Comparison needs at least two distinct integer sampling seeds.")
    runs, summaries = [], []
    for algorithm in ALGORITHMS:
        batch = []
        for seed in seeds if algorithm == "chance_sampling" else (None,):
            delay = spec["averaging_delay"] if algorithm == "cfr_plus" else 0
            config = TrainingConfig(algorithm, delay, seed)
            per_step = config.visits_per_iteration
            if any(b % per_step for b in budgets):
                raise ValueError(f"Budgets must contain whole iterations for {algorithm} ({per_step} visits).")
            trainer = CFRTrainer(config)
            curve = list(learning_curve(trainer, [b // per_step for b in budgets]))
            if [r["state_visits"] for r in curve[1:]] != budgets:
                raise RuntimeError("Traversal count disagrees with comparison budget.")
            batch.append({"config": asdict(config), "history": curve,
                          "peak_traced_bytes_20_steps": memory_probe(config)})
        for index, budget in enumerate(budgets, start=1):
            rows = [run["history"][index] for run in batch]
            summary = {"algorithm": algorithm, "state_visits": budget, "runs": len(batch)}
            for key in ("exploitability_chips", "current_exploitability_chips",
                        "training_seconds", "evaluation_seconds"):
                values = [r[key] for r in rows]
                summary[key] = {"mean": mean(values), "min": min(values), "max": max(values),
                                "sample_sd": stdev(values) if len(values) > 1 else None}
            summaries.append(summary)
        runs.extend(batch)
    return {"game": "kuhn", "python_version": platform.python_version(),
            "platform": platform.platform(), "config": spec, "runs": runs, "summary": summaries}
