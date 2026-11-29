import json
from pathlib import Path
import random
import tempfile
import unittest

from poker_lab.cfr import CFRTrainer
from poker_lab.evaluation import best_response, evaluate, expected_value
from poker_lab.game import Observation
from poker_lab.strategy import Strategy, load_model, save_model


class EvaluationTests(unittest.TestCase):
    def test_analytic_equilibrium_value_and_exploitability(self):
        metrics = evaluate(Strategy.equilibrium())
        self.assertAlmostEqual(metrics["self_play_first_seat_chips"], -1 / 18, places=12)
        self.assertLess(metrics["exploitability_chips"], 1e-12)

    def test_uniform_policy_has_known_values(self):
        metrics = evaluate(Strategy.uniform())
        self.assertAlmostEqual(metrics["self_play_first_seat_chips"], 1 / 8)
        self.assertAlmostEqual(metrics["best_response_first_seat_chips"], 1 / 2)
        self.assertAlmostEqual(metrics["best_response_second_seat_chips"], 5 / 12)
        self.assertAlmostEqual(metrics["exploitability_chips"], 11 / 24)

    def test_best_response_policy_realizes_reported_value(self):
        opponent = Strategy.uniform()
        for player in (0, 1):
            value, response = best_response(opponent, player)
            actual = (expected_value(response, opponent) if player == 0
                      else -expected_value(opponent, response))
            self.assertAlmostEqual(value, actual)
            for key, probabilities in response.table.items():
                if key.startswith(str(player)):
                    self.assertIn(probabilities, ((1.0, 0.0), (0.0, 1.0)))


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trained = CFRTrainer().train(10000)

    def test_cfr_converges_without_analytic_policy_input(self):
        metrics = evaluate(self.trained)
        self.assertLess(metrics["exploitability_chips"], 0.01)
        self.assertAlmostEqual(metrics["self_play_first_seat_chips"], -1 / 18, delta=0.002)
        self.assertGreater(metrics["vs_uniform_first_seat_chips"], 0)
        self.assertGreater(metrics["vs_uniform_second_seat_chips"], 0)

    def test_training_is_deterministic_and_incremental(self):
        first = CFRTrainer()
        first.train(40)
        first.train(60)
        second = CFRTrainer()
        second.train(100)
        self.assertEqual(first.iterations, 100)
        self.assertEqual(first.average_strategy().to_dict(), second.average_strategy().to_dict())

    def test_probabilities_are_normalized(self):
        for values in self.trained.table.values():
            self.assertAlmostEqual(sum(values), 1)
            self.assertTrue(all(0 <= p <= 1 for p in values))

    def test_invalid_iteration_counts_fail(self):
        for value in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                CFRTrainer().train(value)

    def test_invalid_model_probabilities_fail(self):
        for values in ((-0.1, 1.1), (0.2, 0.2), (float("nan"), 0), (float("inf"), 0), (1,)):
            table = self.trained.to_dict()
            table["0:J:-"] = values
            with self.assertRaises(ValueError):
                Strategy(table)
        table = self.trained.to_dict()
        del table["0:J:-"]
        with self.assertRaises(ValueError):
            Strategy(table)

    def test_model_round_trip_and_schema_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agent.json"
            save_model(path, self.trained, iterations=10000)
            restored, metadata = load_model(path)
            self.assertEqual(restored.to_dict(), self.trained.to_dict())
            self.assertEqual(metadata["iterations"], 10000)
            data = json.loads(path.read_text())
            data["action_order"] = ["b", "p"]
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_model(path)
            path.write_text("[]")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_sampling_uses_only_the_observation(self):
        obs = Observation(0, "J", "")
        left, right = random.Random(20), random.Random(20)
        self.assertEqual([self.trained.sample(obs, left) for _ in range(100)],
                         [self.trained.sample(obs, right) for _ in range(100)])


if __name__ == "__main__":
    unittest.main()
