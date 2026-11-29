"""Deterministic full-tree, simultaneous-update counterfactual regret minimization.

Every iteration visits all six deals. Strategies are frozen for an entire
iteration; regrets are weighted by opponent reach and chance. The returned
average policy is weighted by the acting player's own reach probability.
"""

from dataclasses import dataclass, field

from .game import ACTIONS, DEALS, INFO_KEYS, State
from .strategy import Strategy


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


class CFRTrainer:
    def __init__(self) -> None:
        self.nodes = {key: Node() for key in INFO_KEYS}
        self.iterations = 0

    def step(self) -> None:
        policies = {key: node.current() for key, node in self.nodes.items()}
        regret_delta = {key: [0.0, 0.0] for key in INFO_KEYS}
        average_delta = {key: [0.0, 0.0] for key in INFO_KEYS}
        chance = 1.0 / len(DEALS)

        def visit(state: State, reach: tuple[float, float]) -> float:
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
            sign = 1 if player == 0 else -1
            for index in range(2):
                regret_delta[key][index] += chance * reach[1 - player] * sign * (utilities[index] - value)
                average_delta[key][index] += chance * reach[player] * policy[index]
            return value

        for cards in DEALS:
            visit(State(cards), (1.0, 1.0))
        for key, node in self.nodes.items():
            for index in range(2):
                node.regrets[index] += regret_delta[key][index]
                node.strategy_sum[index] += average_delta[key][index]
        self.iterations += 1

    def train(self, iterations: int) -> Strategy:
        if type(iterations) is not int or iterations < 1:
            raise ValueError("Iterations must be a positive integer.")
        for _ in range(iterations):
            self.step()
        return self.average_strategy()

    def average_strategy(self) -> Strategy:
        return Strategy({key: node.average() for key, node in self.nodes.items()})
