import math
import random
import unittest

from poker_lab.cfr import CFRTrainer, TrainingConfig, frozen_deltas
from poker_lab.evaluation import evaluate
from poker_lab.game import DEALS, INFO_KEYS
from poker_lab.strategy import Strategy
from tools.verify_normal_form import PLANS, compare, matrix_entry


class UpdateTests(unittest.TestCase):
    def test_first_full_tree_update_and_actor_perspective(self):
        trainer = CFRTrainer()
        trainer.step()
        for key, average_entry in (("0:Q:pb", 1/12), ("1:Q:b", 1/6)):
            node = trainer.nodes[key]
            self.assertAlmostEqual(node.regrets[0], -1/12)
            self.assertAlmostEqual(node.regrets[1], 1/12)
            for entry in node.strategy_sum:
                self.assertAlmostEqual(entry, average_entry)
        self.assertEqual(trainer.state_visits, 54)
        self.assertEqual(trainer.average_strategy().table, Strategy.uniform().table)
        self.assertEqual(trainer.current_strategy().table["0:Q:pb"], (0, 1))

    def test_zero_own_reach_still_learns_counterfactual_regret(self):
        policy = Strategy.uniform().to_dict()
        policy["0:Q:-"] = (0, 1)
        regret, average, _ = frozen_deltas(policy, DEALS, 1/6)
        self.assertEqual(average["0:Q:pb"], [0.0, 0.0])
        self.assertAlmostEqual(regret["0:Q:pb"][1], 1/12)

    def test_plus_aggregates_then_clips_and_refreezes_between_seats(self):
        trainer = CFRTrainer(TrainingConfig("cfr_plus"))
        trainer.step()
        self.assertEqual(trainer.state_visits, 108)
        self.assertEqual(trainer.nodes["0:Q:pb"].regrets[0], 0)
        self.assertAlmostEqual(trainer.nodes["0:Q:pb"].regrets[1], 1/12)
        # The newly updated first seat always opens a bet. Q faces twice the
        # opponent reach of the simultaneous first iteration.
        self.assertEqual(trainer.nodes["1:Q:b"].regrets[0], 0)
        self.assertAlmostEqual(trainer.nodes["1:Q:b"].regrets[1], 1/6)
        self.assertEqual(trainer.average_strategy().table, Strategy.uniform().table)

    def test_plus_delayed_linear_realization_average(self):
        trainer = CFRTrainer(TrainingConfig("cfr_plus", averaging_delay=2))
        trainer.train(2)
        self.assertTrue(all(n.strategy_sum == [0, 0] for n in trainer.nodes.values()))
        expected = [0.0, 0.0]
        for weight in (1, 2, 3):
            strategy = trainer.current_strategy().table
            for a in (0, 1):
                expected[a] += weight / 3 * strategy["0:Q:-"][0] * strategy["0:Q:pb"][a]
            trainer.step()
        for a in (0, 1):
            self.assertAlmostEqual(trainer.nodes["0:Q:pb"].strategy_sum[a], expected[a])
        self.assertTrue(all(min(n.regrets) >= 0 for n in trainer.nodes.values()))

    def test_one_sampled_step_visits_one_complete_deal(self):
        trainer = CFRTrainer(TrainingConfig("chance_sampling", seed=17))
        deal = random.Random(17).choice(DEALS)
        regret, average, visits = frozen_deltas(Strategy.uniform().table, [deal], 1.0)
        trainer.step()
        self.assertEqual(visits, trainer.state_visits)
        self.assertEqual(visits, 9)
        for k in INFO_KEYS:
            self.assertEqual(trainer.nodes[k].regrets, regret[k])
            self.assertEqual(trainer.nodes[k].strategy_sum, average[k])

    def test_frozen_sampled_regrets_and_average_increments(self):
        rng = random.Random(318)
        profile = {}
        for key in INFO_KEYS:
            p = rng.uniform(0.05, 0.95)
            profile[key] = (p, 1-p)
        exact = frozen_deltas(profile, DEALS, 1/6)
        possible = [frozen_deltas(profile, [deal], 1.0) for deal in DEALS]
        n = 6000
        empirical = [{k: [0.0, 0.0] for k in INFO_KEYS} for _ in range(2)]
        for _ in range(n):
            draw = frozen_deltas(profile, [rng.choice(DEALS)], 1.0)
            for table in (0, 1):
                for key in INFO_KEYS:
                    for a in (0, 1):
                        empirical[table][key][a] += draw[table][key][a]
        for table in (0, 1):
            for key in INFO_KEYS:
                for a in (0, 1):
                    values = [d[table][key][a] for d in possible]
                    target = exact[table][key][a]
                    self.assertAlmostEqual(sum(values)/6, target, places=14)
                    variance = sum((v-target)**2 for v in values)/6
                    self.assertAlmostEqual(empirical[table][key][a]/n, target,
                                           delta=5*math.sqrt(variance/n) + 1e-12)

    def test_variant_equilibrium_quality(self):
        for config, budget, threshold in ((TrainingConfig("cfr_plus"), 500, 0.006),
                                          (TrainingConfig("chance_sampling", seed=7), 8000, 0.035)):
            strategy = CFRTrainer(config).train(budget)
            self.assertLess(evaluate(strategy)["exploitability_chips"], threshold)

    def test_algorithm_contracts_reject_incompatible_options(self):
        for args in (("other",), ("chance_sampling", 1), ("full_tree_cfr", 0, 5),
                     ("cfr_plus", -1), ("cfr_plus", True), ("chance_sampling", 0, "7")):
            with self.assertRaises(ValueError):
                TrainingConfig(*args)


class NormalFormTests(unittest.TestCase):
    def test_tree_matches_independent_strategic_form(self):
        matrix = [[matrix_entry(p, q) for q in PLANS] for p in PLANS]
        profile = CFRTrainer().train(6)
        for strategy in (Strategy.uniform(), Strategy.equilibrium(), profile):
            self.assertLess(compare(matrix, strategy), 1e-12)

    def test_multiple_equilibria_have_the_same_value(self):
        for alpha in (0, 1/6, 1/3):
            table = Strategy.equilibrium().to_dict()
            for key, p in (("0:J:-", alpha), ("0:K:-", 3*alpha), ("0:Q:pb", alpha + 1/3)):
                table[key] = (1-p, p)
            metrics = evaluate(Strategy(table))
            self.assertLess(metrics["exploitability_chips"], 1e-12)
            self.assertAlmostEqual(metrics["self_play_first_seat_chips"], -1/18)
