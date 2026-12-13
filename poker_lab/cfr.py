"""Tabular CFR on Kuhn's six deals. Each pass uses a frozen strategy profile."""

from dataclasses import dataclass, field
import random
from typing import Mapping

from .game import ACTIONS, DEALS, DECISION_HISTORIES, INFO_KEYS, TERMINAL_HISTORIES, State
from .strategy import Strategy

ALGORITHMS = ("full_tree_cfr", "cfr_plus", "chance_sampling")
STATES_PER_DEAL = len(DECISION_HISTORIES) + len(TERMINAL_HISTORIES)


@dataclass(frozen=True)
class TrainingConfig:
    algorithm: str = "full_tree_cfr"
    averaging_delay: int = 0
    seed: int | None = None

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm {self.algorithm!r}. Choose one of {ALGORITHMS}.")
        if type(self.averaging_delay) is not int or self.averaging_delay < 0:
            raise ValueError("Averaging delay must be a nonnegative integer.")
        if self.averaging_delay and self.algorithm != "cfr_plus":
            raise ValueError("Only CFR+ supports delayed averaging.")
        if self.seed is not None and (type(self.seed) is not int or self.algorithm != "chance_sampling"):
            raise ValueError("An integer training seed applies only to chance_sampling.")

    @property
    def visits_per_iteration(self) -> int:
        deals = 1 if self.algorithm == "chance_sampling" else len(DEALS)
        passes = 2 if self.algorithm == "cfr_plus" else 1
        return passes * deals * STATES_PER_DEAL


@dataclass
class Node:
    regrets: list[float] = field(default_factory=lambda: [0.0, 0.0])
    strategy_sum: list[float] = field(default_factory=lambda: [0.0, 0.0])

    def current(self) -> tuple[float, float]:
        positive = [max(0.0, r) for r in self.regrets]
        total = sum(positive)
        return tuple(r / total for r in positive) if total else (0.5, 0.5)

    def average(self) -> tuple[float, float]:
        total = sum(self.strategy_sum)
        return tuple(p / total for p in self.strategy_sum) if total else (0.5, 0.5)


def frozen_deltas(policies: Mapping[str, tuple[float, float]], deals, chance_weight: float,
                  updating_player: int | None = None):
    """Return raw regret increments, average increments and actual state visits.

    chance_weight is p(deal) in an exact pass or p(deal)/q(deal) in a sampled
    pass. Both actions are traversed even when a policy assigns one zero mass.
    """
    regret_delta = {key: [0.0, 0.0] for key in INFO_KEYS}
    average_delta = {key: [0.0, 0.0] for key in INFO_KEYS}
    visits = 0

    def visit(state: State, reach: tuple[float, float]) -> float:
        nonlocal visits
        visits += 1
        if state.terminal:
            return float(state.payoff(0))
        player = state.player
        key = state.observe().key
        policy = policies[key]
        utilities = []
        for index, action in enumerate(ACTIONS):
            child_reach = list(reach)
            child_reach[player] *= policy[index]
            utilities.append(visit(state.apply(action), tuple(child_reach)))
        value = sum(p * u for p, u in zip(policy, utilities))
        if updating_player is None or player == updating_player:
            sign = 1 if player == 0 else -1
            for index in range(2):
                regret_delta[key][index] += chance_weight * reach[1-player] * sign * (utilities[index] - value)
                average_delta[key][index] += chance_weight * reach[player] * policy[index]
        return value

    for cards in deals:
        visit(State(cards), (1.0, 1.0))
    return regret_delta, average_delta, visits


class CFRTrainer:
    def __init__(self, config: TrainingConfig = TrainingConfig()) -> None:
        self.config = config
        self.nodes = {key: Node() for key in INFO_KEYS}
        self.iterations = 0
        self.state_visits = 0
        self.at_iteration_boundary = True
        self.rng = random.Random(config.seed) if config.algorithm == "chance_sampling" else None

    def _pass(self, deals, chance_weight, *, player=None, clip=False, average_weight=1):
        policies = {key: node.current() for key, node in self.nodes.items()}
        regrets, averages, visits = frozen_deltas(policies, deals, chance_weight, player)
        for key, node in self.nodes.items():
            for index in range(2):
                updated = node.regrets[index] + regrets[key][index]
                node.regrets[index] = max(0.0, updated) if clip else updated
                node.strategy_sum[index] += average_weight * averages[key][index]
        self.state_visits += visits

    def step(self) -> None:
        if not self.at_iteration_boundary:
            raise ValueError("An update was interrupted. Reload the last complete checkpoint.")
        self.at_iteration_boundary = False
        chance = 1.0 / len(DEALS)
        if self.config.algorithm == "full_tree_cfr":
            # Reference CFR. Both seats learn from the same snapshot of all six deals.
            self._pass(DEALS, chance)
        elif self.config.algorithm == "cfr_plus":
            # Aggregate all hidden deals before clipping. Seat 2 sees seat 1's update.
            weight = max(0, self.iterations + 1 - self.config.averaging_delay)
            for player in (0, 1):
                self._pass(DEALS, chance, player=player, clip=True, average_weight=weight)
        else:
            # One uniform ordered deal. p(deal)/q(deal) = (1/6)/(1/6) = 1.
            self._pass((self.rng.choice(DEALS),), 1.0)
        self.iterations += 1
        self.at_iteration_boundary = True

    def train(self, iterations: int) -> Strategy:
        if type(iterations) is not int or iterations < 1:
            raise ValueError("Iterations must be a positive integer.")
        for _ in range(iterations):
            self.step()
        return self.average_strategy()

    def current_strategy(self) -> Strategy:
        return Strategy({key: node.current() for key, node in self.nodes.items()})

    def average_strategy(self) -> Strategy:
        return Strategy({key: node.average() for key, node in self.nodes.items()})
