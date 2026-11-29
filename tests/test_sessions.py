import json
from pathlib import Path
import random
import tempfile
import unittest

from poker_lab.game import Observation
from poker_lab.session import SessionStopped, play_hand, read_session, validate_hand
from poker_lab.strategy import Strategy


class SessionTests(unittest.TestCase):
    def test_both_seats_receive_only_observations_and_complete_legal_hands(self):
        for seat in (0, 1):
            seen = []

            def choose(obs):
                self.assertIsInstance(obs, Observation)
                self.assertEqual(obs.player, seat)
                self.assertFalse(hasattr(obs, "cards"))
                seen.append(obs)
                return "b"

            record = play_hand(("J", "K"), seat, Strategy.uniform(), random.Random(42), choose)
            final = validate_hand(record)
            self.assertTrue(final.terminal)
            self.assertTrue(seen)

    def test_stopping_does_not_return_a_completed_hand(self):
        def stop(obs):
            raise SessionStopped

        with self.assertRaises(SessionStopped):
            play_hand(("J", "K"), 0, Strategy.uniform(), random.Random(1), stop)

    def test_replay_round_trip_uses_saved_policy(self):
        strategy = Strategy.equilibrium()
        hand = play_hand(("J", "K"), 0, strategy, random.Random(2), lambda obs: "p")
        header = {"kind": "session", "format_version": 1, "game": "kuhn",
                  "probabilities": strategy.to_dict()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.jsonl"
            path.write_text(json.dumps(header) + "\n" + json.dumps(hand) + "\n", encoding="utf-8")
            restored, hands = read_session(path)
            self.assertEqual(restored.to_dict(), strategy.to_dict())
            self.assertEqual(hands, [hand])

    def test_replay_rejects_changed_payoff_and_illegal_or_incomplete_actions(self):
        hand = {"kind": "hand", "cards": ["J", "K"], "human_seat": 0,
                "actions": ["p", "p"], "human_net_chips": -1}
        validate_hand(hand)
        bad_records = [dict(hand, human_net_chips=1), dict(hand, actions=["p"]),
                       dict(hand, actions=["p", "p", "b"]), dict(hand, human_seat=2),
                       dict(hand, cards=["J", "J"])]
        for bad in bad_records:
            with self.assertRaises(ValueError):
                validate_hand(bad)

    def test_empty_or_invalid_replay_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.jsonl"
            for content in ("", "[]\n", '{"kind":"hand"}\n'):
                path.write_text(content)
                with self.assertRaises(ValueError):
                    read_session(path)


if __name__ == "__main__":
    unittest.main()
