"""Human/agent sessions and validated replay files."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .game import ACTIONS, Observation, State, action_names
from .strategy import Strategy


class SessionStopped(Exception):
    """The human ended a session; an incomplete hand is not logged."""


@dataclass(frozen=True)
class PublicTurn:
    player: int
    history: str


def describe_history(history: str) -> str:
    if not history:
        return "No actions yet."
    parts = []
    for index, action in enumerate(history):
        name = action_names(history[:index])[ACTIONS.index(action)]
        parts.append(f"Seat {index % 2 + 1}: {name}")
    return "; ".join(parts)


def play_hand(cards: tuple[str, str], human_seat: int, strategy: Strategy,
              rng: random.Random,
              choose: Callable[[Observation], str],
              on_bot: Callable[[PublicTurn, str], None] | None = None) -> dict:
    if type(human_seat) is not int or human_seat not in (0, 1):
        raise ValueError("Human seat must be 0 or 1.")
    state = State(cards)
    actions = []
    while not state.terminal:
        observation = state.observe()
        if state.player == human_seat:
            action = choose(observation)
        else:
            action = strategy.sample(observation, rng)
            if on_bot:
                on_bot(PublicTurn(state.player, state.history), action)
        state = state.apply(action)
        actions.append(action)
    return {
        "kind": "hand", "cards": list(cards), "human_seat": human_seat,
        "actions": actions, "human_net_chips": state.payoff(human_seat),
    }


def validate_hand(record: dict) -> State:
    if not isinstance(record, dict) or record.get("kind") != "hand":
        raise ValueError("Expected a completed hand record.")
    seat = record.get("human_seat")
    if type(seat) is not int or seat not in (0, 1):
        raise ValueError("Invalid human seat in replay.")
    cards, actions = record.get("cards"), record.get("actions")
    if not isinstance(cards, list) or not isinstance(actions, list):
        raise ValueError("Replay cards and actions must be lists.")
    state = State(tuple(cards))
    for action in actions:
        state = state.apply(action)
    if not state.terminal:
        raise ValueError("Replay contains an incomplete hand.")
    if type(record.get("human_net_chips")) is not int or record["human_net_chips"] != state.payoff(seat):
        raise ValueError("Replay result does not match the recorded actions.")
    return state


def read_session(path: str | Path) -> tuple[Strategy, list[dict]]:
    with Path(path).open(encoding="utf-8") as stream:
        first = stream.readline()
        if not first:
            raise ValueError("Replay file is empty.")
        header = json.loads(first)
        if (not isinstance(header, dict) or header.get("kind") != "session"
                or header.get("format_version") != 1 or header.get("game") != "kuhn"):
            raise ValueError("Expected a version 1 Kuhn session header.")
        strategy = Strategy(header["probabilities"])
        hands = []
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            validate_hand(record)
            hands.append(record)
    return strategy, hands
