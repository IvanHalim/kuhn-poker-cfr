"""Kuhn poker: two players, three cards, one-chip ante and bet, no raises.

History encodes passive actions as p and aggressive actions as b. At an
unopened pot these mean check/bet; facing a bet they mean fold/call.
Only Observation objects should be passed to a playing agent.
"""

from dataclasses import dataclass
from itertools import permutations

CARDS = ("J", "Q", "K")
DEALS = tuple(permutations(CARDS, 2))
DECISION_HISTORIES = ("", "p", "b", "pb")
TERMINAL_HISTORIES = ("pp", "bp", "bb", "pbp", "pbb")
ACTIONS = ("p", "b")


def action_names(history: str) -> tuple[str, str]:
    if history not in DECISION_HISTORIES:
        raise ValueError("There are no actions at this history.")
    return ("fold", "call") if history.endswith("b") else ("check", "bet")


@dataclass(frozen=True)
class Observation:
    """Everything an acting player can know; no opponent card or future deal."""

    player: int
    card: str
    history: str

    def __post_init__(self) -> None:
        if self.history not in DECISION_HISTORIES:
            raise ValueError("An observation must be a decision point.")
        if self.player not in (0, 1) or self.player != len(self.history) % 2:
            raise ValueError("The player does not match the action history.")
        if self.card not in CARDS:
            raise ValueError("Unknown card.")

    @property
    def key(self) -> str:
        return f"{self.player}:{self.card}:{self.history or '-'}"


def observations() -> tuple[Observation, ...]:
    return tuple(Observation(len(h) % 2, card, h)
                 for h in DECISION_HISTORIES for card in CARDS)


INFO_KEYS = tuple(obs.key for obs in observations())


@dataclass(frozen=True)
class State:
    """Full simulator state. Training/evaluation may traverse all possible deals."""

    cards: tuple[str, str]
    history: str = ""

    def __post_init__(self) -> None:
        if self.cards not in DEALS:
            raise ValueError("Deal two distinct cards from J, Q, K.")
        if self.history not in DECISION_HISTORIES + TERMINAL_HISTORIES:
            raise ValueError("Invalid action history.")

    @property
    def terminal(self) -> bool:
        return self.history in TERMINAL_HISTORIES

    @property
    def player(self) -> int:
        if self.terminal:
            raise ValueError("A finished hand has no acting player.")
        return len(self.history) % 2

    def observe(self) -> Observation:
        return Observation(self.player, self.cards[self.player], self.history)

    def apply(self, action: str) -> "State":
        if self.terminal:
            raise ValueError("This hand has already finished.")
        if action not in ACTIONS:
            raise ValueError("Choose p or b.")
        return State(self.cards, self.history + action)

    def payoff(self, player: int = 0) -> int:
        """Net chips, including the ante. A won pot is not all profit."""
        if player not in (0, 1):
            raise ValueError("Player must be 0 or 1.")
        if not self.terminal:
            raise ValueError("Payoffs are only defined for completed hands.")
        if self.history == "bp":
            value = 1
        elif self.history == "pbp":
            value = -1
        else:
            stake = 1 if self.history == "pp" else 2
            value = stake if CARDS.index(self.cards[0]) > CARDS.index(self.cards[1]) else -stake
        return value if player == 0 else -value
