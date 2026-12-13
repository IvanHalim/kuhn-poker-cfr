"""Validated behavioral strategies, model serialization and agent sampling."""

import json
import math
import random
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .game import ACTIONS, INFO_KEYS, Observation
from .storage import write_json


def format_probability(p: float, digits: int = 1) -> str:
    """Keep rare actions distinguishable from impossible actions in the trainer."""
    percent = round(100 * p, digits)
    unit = 10 ** -digits
    if 0 < p and percent == 0:
        return f"<{unit:.{digits}f}%"
    if p < 1 and percent == 100:
        return f">{100-unit:.{digits}f}%"
    return f"{percent:.{digits}f}%"


class Strategy:
    def __init__(self, table: Mapping[str, tuple[float, float]]) -> None:
        if not isinstance(table, Mapping):
            raise ValueError("A strategy must be a mapping of information sets to probabilities.")
        if set(table) != set(INFO_KEYS):
            raise ValueError("A strategy must contain exactly the 12 Kuhn information sets.")
        clean = {}
        for key, values in table.items():
            if len(values) != 2:
                raise ValueError(f"Expected two action probabilities at {key}.")
            probabilities = tuple(float(v) for v in values)
            if any(not math.isfinite(v) or v < 0 or v > 1 for v in probabilities):
                raise ValueError(f"Invalid probabilities at {key}.")
            if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Probabilities must sum to one at {key}.")
            clean[key] = probabilities
        self.table = MappingProxyType(clean)

    def probabilities(self, observation: Observation) -> tuple[float, float]:
        return self.table[observation.key]

    def sample(self, observation: Observation, rng: random.Random) -> str:
        return ACTIONS[0 if rng.random() < self.probabilities(observation)[0] else 1]

    def to_dict(self) -> dict[str, list[float]]:
        return {key: list(values) for key, values in self.table.items()}

    @classmethod
    def uniform(cls) -> "Strategy":
        return cls({key: (0.5, 0.5) for key in INFO_KEYS})

    @classmethod
    def equilibrium(cls) -> "Strategy":
        """One analytic Kuhn equilibrium (first player's alpha = 1/3).

        This is a verification fixture, not the source of the trained model.
        """
        aggressive = {
            "0:J:-": 1 / 3, "0:Q:-": 0.0, "0:K:-": 1.0,
            "0:J:pb": 0.0, "0:Q:pb": 2 / 3, "0:K:pb": 1.0,
            "1:J:p": 1 / 3, "1:Q:p": 0.0, "1:K:p": 1.0,
            "1:J:b": 0.0, "1:Q:b": 1 / 3, "1:K:b": 1.0,
        }
        return cls({key: (1 - p, p) for key, p in aggressive.items()})


def save_model(path: str | Path, strategy: Strategy, *, iterations: int,
               metrics: dict | None = None, algorithm: str = "full_tree_cfr") -> None:
    if type(iterations) is not int or iterations < 0:
        raise ValueError("Model iterations must be a nonnegative integer.")
    data = {
        "format_version": 1, "game": "kuhn", "algorithm": algorithm,
        "iterations": iterations, "action_order": ["p", "b"],
        "probabilities": strategy.to_dict(), "metrics": metrics or {},
    }
    write_json(path, data)


def load_model(path: str | Path) -> tuple[Strategy, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON model object.")
    if data.get("kind") == "trainer_checkpoint":
        raise ValueError("Playing and evaluation require an exported policy. Use resume for a checkpoint.")
    if data.get("format_version") != 1 or data.get("game") != "kuhn":
        raise ValueError("Expected a version 1 Kuhn model.")
    if data.get("action_order") != ["p", "b"]:
        raise ValueError("The model's action ordering is incompatible.")
    if type(data.get("iterations")) is not int or data["iterations"] < 0:
        raise ValueError("Model iterations must be a nonnegative integer.")
    return Strategy(data["probabilities"]), data
