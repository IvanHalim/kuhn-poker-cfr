"""One-action deviations conditioned on a player's pre-decision observation."""

from dataclasses import dataclass

from .evaluation import continuation_value
from .game import ACTIONS, CARDS, Observation, State, action_names
from .strategy import Strategy, format_probability


@dataclass(frozen=True)
class Decision:
    observation: Observation
    opponent_likelihoods: dict[str, float]
    own_prefix_probability: float
    posterior: dict[str, float] | None
    action_values: tuple[float, float] | None
    frequencies: tuple[float, float]

    def gap(self, action: str) -> float | None:
        index = ACTIONS.index(action)
        if self.action_values is None:
            return None
        return max(self.action_values) - self.action_values[index]


def analyze(observation: Observation, opponent: Strategy, continuation: Strategy) -> Decision:
    """Fix past own actions and try each legal action. Future own play follows continuation.

    Given our card, both remaining ranks have prior 1/2. Only the likelihood of
    observed opponent actions depends on the hidden rank. A zero own prefix under
    the reference is reported separately: the human could deliberately choose it.
    """
    seat = observation.player
    likelihoods = {rank: 1.0 for rank in CARDS if rank != observation.card}
    own_prefix = 1.0
    for t, action in enumerate(observation.history):
        prefix, actor, index = observation.history[:t], t % 2, ACTIONS.index(action)
        if actor == seat:
            own_obs = Observation(seat, observation.card, prefix)
            own_prefix *= continuation.probabilities(own_obs)[index]
        else:
            for rank in likelihoods:
                other_obs = Observation(actor, rank, prefix)
                likelihoods[rank] *= opponent.probabilities(other_obs)[index]

    total = sum(likelihoods.values())  # the common prior 1/2 cancels
    frequencies = continuation.probabilities(observation)
    if total == 0:
        return Decision(observation, likelihoods, own_prefix, None, None, frequencies)
    posterior = {rank: weight / total for rank, weight in likelihoods.items()}

    first, second = (continuation, opponent) if seat == 0 else (opponent, continuation)
    values = [0.0, 0.0]
    for rank, probability in posterior.items():
        cards = (observation.card, rank) if seat == 0 else (rank, observation.card)
        state = State(cards, observation.history)
        for i, action in enumerate(ACTIONS):
            value = continuation_value(state.apply(action), first, second)
            values[i] += probability * (value if seat == 0 else -value)
    return Decision(observation, likelihoods, own_prefix, posterior, tuple(values), frequencies)


def describe_decision(decision: Decision) -> list[str]:
    names = action_names(decision.observation.history)
    lines = ["Reference policy: " + ", ".join(f"{n} {format_probability(p)}"
                                               for n, p in zip(names, decision.frequencies))]
    lines.append("Opponent ranks (equal prior), likelihood of observed opponent actions: " +
                 ", ".join(f"{c} {p:.4g}" for c, p in decision.opponent_likelihoods.items()))
    if decision.own_prefix_probability == 0:
        lines.append("Your earlier move has zero reference probability. Analysis fixes that move as played.")
    if decision.posterior is None:
        lines.append("Opponent assigns zero probability to this history. Posterior and action values undefined.")
        return lines
    lines.append("Posterior: " + ", ".join(f"{c} {format_probability(p, 2)}"
                                           for c, p in decision.posterior.items()))
    lines.append("Actor's net chips per hand from each choice: " +
                 ", ".join(f"{n} {v:+.6f}" for n, v in zip(names, decision.action_values)))
    spread = abs(decision.action_values[0] - decision.action_values[1])
    if spread <= 1e-12:
        lines.append("Equal values to numerical precision. Either action earns the same expectation here.")
    elif spread <= 0.01:
        lines.append(f"Near tie (within 0.01 chip). The local difference is {spread:.6g} chip.")
    return lines
