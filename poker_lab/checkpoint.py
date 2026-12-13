"""Version 1 Kuhn optimizer checkpoints, saved at complete iteration boundaries."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import random

from .cfr import CFRTrainer, TrainingConfig
from .game import ACTIONS, INFO_KEYS
from .storage import write_json


def save_checkpoint(path: str | Path, trainer: CFRTrainer) -> None:
    if not trainer.at_iteration_boundary:
        raise ValueError("Cannot save an incomplete training iteration.")
    write_json(path, {
        "kind": "trainer_checkpoint", "format_version": 1, "game": "kuhn",
        "action_order": list(ACTIONS), "config": asdict(trainer.config),
        "iterations": trainer.iterations, "state_visits": trainer.state_visits,
        "regrets": {k: n.regrets for k, n in trainer.nodes.items()},
        "strategy_sum": {k: n.strategy_sum for k, n in trainer.nodes.items()},
        "rng_state": trainer.rng.getstate() if trainer.rng is not None else None,
    })


def _read_table(data, name, *, nonnegative):
    table = data.get(name)
    if not isinstance(table, dict) or set(table) != set(INFO_KEYS):
        raise ValueError(f"Checkpoint {name} must contain all 12 information sets.")
    for key, row in table.items():
        if not isinstance(row, list) or len(row) != len(ACTIONS):
            raise ValueError(f"Invalid {name} row at {key}.")
        try:
            valid = all(type(x) in (int, float) and math.isfinite(x)
                        and (not nonnegative or x >= 0) for x in row)
            positive_mass = sum(max(0.0, float(x)) for x in row) if valid else math.inf
        except OverflowError:
            positive_mass = math.inf
        if not math.isfinite(positive_mass):
            raise ValueError(f"Invalid {name} entry at {key}.")
    return table


def load_checkpoint(path: str | Path, expected: TrainingConfig | None = None) -> CFRTrainer:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("kind") != "trainer_checkpoint"
            or type(data.get("format_version")) is not int or data["format_version"] != 1
            or data.get("game") != "kuhn" or data.get("action_order") != list(ACTIONS)):
        raise ValueError("Resume requires a version 1 Kuhn trainer checkpoint with action order [p, b].")
    config_data = data.get("config")
    if not isinstance(config_data, dict) or set(config_data) != {"algorithm", "seed", "averaging_delay"}:
        raise ValueError("Incomplete or incompatible checkpoint algorithm configuration.")
    config = TrainingConfig(**config_data)
    if expected is not None and expected != config:
        raise ValueError(f"Checkpoint configuration {config} differs from requested {expected}.")
    iterations = data.get("iterations")
    visits = data.get("state_visits")
    if (type(iterations) is not int or iterations < 0 or type(visits) is not int
            or visits != iterations * config.visits_per_iteration):
        raise ValueError("Invalid checkpoint iteration or traversal count.")
    regrets = _read_table(data, "regrets", nonnegative=config.algorithm == "cfr_plus")
    averages = _read_table(data, "strategy_sum", nonnegative=True)
    trainer = CFRTrainer(config)
    for key, node in trainer.nodes.items():
        node.regrets = regrets[key]
        node.strategy_sum = averages[key]
    trainer.iterations = iterations
    trainer.state_visits = visits
    if "rng_state" not in data:
        raise ValueError("Checkpoint lacks RNG state.")
    state = data["rng_state"]
    if trainer.rng is not None:
        # CPython Random.getstate(): version, 624 MT words plus index, Gaussian cache.
        if (not isinstance(state, list) or len(state) != 3 or type(state[0]) is not int
                or state[0] != random.Random.VERSION
                or not isinstance(state[1], list) or len(state[1]) != 625 or state[2] is not None):
            raise ValueError("Incompatible sampled checkpoint RNG state.")
        words, index = state[1][:-1], state[1][-1]
        if (any(type(w) is not int or not 0 <= w < 2**32 for w in words) or not any(words)
                or type(index) is not int or not 0 <= index <= 624):
            raise ValueError("Invalid sampled checkpoint RNG state.")
        trainer.rng.setstate((state[0], tuple(state[1]), None))
    elif state is not None:
        raise ValueError("Deterministic checkpoints cannot contain sampled RNG state.")
    return trainer
