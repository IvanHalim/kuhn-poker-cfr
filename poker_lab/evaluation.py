"""Exact expected value and information-set-constrained best responses.

Each player has six binary decisions, so all 64 pure policies can be enumerated.
A policy chooses the same action for a private card/public history regardless
of the opponent's hidden card. Maximizing separately for each deal would cheat.
This deliberately simple evaluator is only suitable for tiny games.
"""

from itertools import product

from .game import ACTIONS, DEALS, INFO_KEYS, State
from .strategy import Strategy


def continuation_value(state: State, first: Strategy, second: Strategy) -> float:
    """First seat's net chips under fixed policies from a dealt simulator state."""
    if state.terminal:
        return float(state.payoff(0))
    probabilities = (first, second)[state.player].probabilities(state.observe())
    return sum(p * continuation_value(state.apply(action), first, second)
               for p, action in zip(probabilities, ACTIONS))


def expected_value(first: Strategy, second: Strategy) -> float:
    """First seat's expected net chips per hand, averaged over all deals."""
    return sum(continuation_value(State(cards), first, second) for cards in DEALS) / len(DEALS)


def best_response(opponent: Strategy, player: int) -> tuple[float, Strategy]:
    """Return the responding player's value and a legal pure best response."""
    if player not in (0, 1):
        raise ValueError("Player must be 0 or 1.")
    keys = [key for key in INFO_KEYS if key.startswith(f"{player}:")]
    best_value = float("-inf")
    best_policy = None
    for actions in product((0, 1), repeat=len(keys)):
        table = dict(opponent.table)
        for key, action in zip(keys, actions):
            table[key] = (1.0, 0.0) if action == 0 else (0.0, 1.0)
        candidate = Strategy(table)
        value = (expected_value(candidate, opponent) if player == 0
                 else -expected_value(opponent, candidate))
        if value > best_value:
            best_value, best_policy = value, candidate
    return best_value, best_policy


def evaluate(strategy: Strategy) -> dict[str, float]:
    self_play = expected_value(strategy, strategy)
    first_br, _ = best_response(strategy, 0)
    second_br, _ = best_response(strategy, 1)
    nash_conv = max(0.0, first_br + second_br)
    uniform = Strategy.uniform()
    return {
        "self_play_first_seat_chips": self_play,
        "equilibrium_first_seat_chips": -1 / 18,
        "best_response_first_seat_chips": first_br,
        "best_response_second_seat_chips": second_br,
        "first_seat_improvement_available": max(0.0, first_br - self_play),
        "second_seat_improvement_available": max(0.0, second_br + self_play),
        "nash_conv_chips": nash_conv,
        "exploitability_chips": nash_conv / 2,
        "vs_uniform_first_seat_chips": expected_value(strategy, uniform),
        "vs_uniform_second_seat_chips": -expected_value(uniform, strategy),
    }
