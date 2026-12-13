from pathlib import Path
import random
import unittest

from poker_lab.decision import analyze, describe_decision
from poker_lab.evaluation import expected_value
from poker_lab.game import DEALS, Observation, State, observations
from poker_lab.session import play_hand, read_session
from poker_lab.strategy import Strategy, format_probability


class DecisionTests(unittest.TestCase):
    def test_equilibrium_indifference_after_a_bet(self):
        eq = Strategy.equilibrium()
        for history, seat in (("b", 1), ("pb", 0)):
            obs = Observation(seat, "Q", history)
            result = analyze(obs, eq, eq)
            self.assertEqual(result.opponent_likelihoods, {"J": 1/3, "K": 1})
            self.assertEqual(result.posterior, {"J": 0.25, "K": 0.75})
            self.assertEqual(result.action_values, (-1, -1))
            self.assertEqual(result.gap("b"), 0)
        vs_uniform = analyze(obs, Strategy.uniform(), eq)
        self.assertEqual(vs_uniform.posterior, {"J": 0.5, "K": 0.5})
        self.assertEqual(vs_uniform.action_values, (-1, 0))
        self.assertEqual(vs_uniform.gap("p"), 1)

    def test_opponent_and_own_continuation_play_different_roles(self):
        uniform = Strategy.uniform()
        obs = Observation(0, "Q", "")
        for row, check_value in (((1.0, 0.0), -0.5), ((0.0, 1.0), 0.0)):
            policy = uniform.to_dict()
            policy["0:Q:pb"] = row
            result = analyze(obs, uniform, Strategy(policy))
            self.assertEqual(result.action_values, (check_value, 0.5))

    def test_zero_opponent_likelihood_and_deliberate_own_deviation(self):
        eq = Strategy.equilibrium()
        # K never checks under this first-seat fixture. A human can still check.
        obs = Observation(0, "K", "pb")
        off_path = analyze(obs, eq, eq)
        self.assertEqual(off_path.own_prefix_probability, 0)
        self.assertEqual(off_path.posterior, {"J": 1.0, "Q": 0.0})
        self.assertEqual(off_path.action_values, (-1, 2))
        passive = Strategy({key: (1, 0) for key in eq.table})
        impossible = analyze(obs, passive, eq)
        self.assertIsNone(impossible.posterior)
        self.assertIsNone(impossible.action_values)
        self.assertIsNone(impossible.gap("p"))
        self.assertIn("undefined", " ".join(describe_decision(impossible)))

    def test_every_hidden_card_swap_preserves_advice(self):
        eq, uniform = Strategy.equilibrium(), Strategy.uniform()
        for obs in observations():
            deals = [d for d in DEALS if d[obs.player] == obs.card]
            left, right = [analyze(State(d, obs.history).observe(), eq, uniform) for d in deals]
            self.assertEqual(left, right)

    def test_action_display_receives_only_public_information(self):
        events = []
        for card in ("J", "K"):
            play_hand(("Q", card), 0, Strategy.uniform(), random.Random(3),
                      lambda obs: "p", lambda turn, action: events.append((vars(turn), action)))
        self.assertEqual(events, [({"player": 1, "history": "p"}, "p")] * 2)

    def test_original_replay_uses_embedded_policy_without_model_file(self):
        path = Path(__file__).resolve().parents[1] / "examples/sample_session.jsonl"
        policy, hands = read_session(path)
        self.assertEqual(len(hands), 4)
        obs = Observation(1, "J", "b")
        decision = analyze(obs, policy, policy)
        self.assertAlmostEqual(decision.action_values[0], -1)
        self.assertAlmostEqual(decision.action_values[1], -2)

    def test_local_values_predict_whole_tree_one_row_deviations(self):
        rng = random.Random(3)
        profiles = []
        for _ in (0, 1):
            table = {}
            for obs in observations():
                p = rng.uniform(0.1, 0.9)
                table[obs.key] = (p, 1-p)
            profiles.append(Strategy(table))
        original = expected_value(*profiles)
        for obs in observations():
            seat = obs.player
            decision = analyze(obs, profiles[1-seat], profiles[seat])
            reach = 0.0
            for deal in DEALS:
                if deal[seat] == obs.card:
                    mass = 1/6
                    for i, move in enumerate(obs.history):
                        state = State(deal, obs.history[:i])
                        mass *= profiles[state.player].probabilities(state.observe())["pb".index(move)]
                    reach += mass
            mix = sum(p*v for p, v in zip(decision.frequencies, decision.action_values))
            for index, pure in enumerate(((1, 0), (0, 1))):
                modified = profiles.copy()
                table = profiles[seat].to_dict()
                table[obs.key] = pure
                modified[seat] = Strategy(table)
                change = (expected_value(*modified) - original) * (1 if seat == 0 else -1)
                self.assertAlmostEqual(change, reach * (decision.action_values[index] - mix))

    def test_rare_actions_remain_distinct_from_impossible_actions(self):
        self.assertNotEqual(format_probability(1e-10), format_probability(0))
        self.assertNotEqual(format_probability(1-1e-10), format_probability(1))
