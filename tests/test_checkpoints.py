from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from poker_lab.cfr import CFRTrainer, TrainingConfig
from poker_lab.checkpoint import load_checkpoint, save_checkpoint
from poker_lab.storage import write_json
from poker_lab.strategy import Strategy, load_model, save_model


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "training.json"

    def test_round_trip_and_exact_continuation(self):
        for config in (TrainingConfig(), TrainingConfig("cfr_plus", averaging_delay=16),
                       TrainingConfig("chance_sampling", seed=718)):
            full = CFRTrainer(config)
            full.train(61)
            other = self.path.with_suffix(".full")
            save_checkpoint(other, full)
            for split in (0, 13, 44):
                with self.subTest(config=config, split=split):
                    partial = CFRTrainer(config)
                    if split:
                        partial.train(split)
                    save_checkpoint(self.path, partial)
                    restored = load_checkpoint(self.path, expected=config)
                    restored.train(61 - split)
                    save_checkpoint(self.path, restored)
                    self.assertEqual(self.path.read_bytes(), other.read_bytes())
                    self.assertEqual(restored.current_strategy().table, full.current_strategy().table)
                    self.assertEqual(restored.average_strategy().table, full.average_strategy().table)

    def test_policy_and_optimizer_are_distinct(self):
        save_model(self.path, Strategy.uniform(), iterations=0)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            load_checkpoint(self.path)
        save_checkpoint(self.path, CFRTrainer())
        with self.assertRaisesRegex(ValueError, "policy"):
            load_model(self.path)
        with self.assertRaisesRegex(ValueError, "configuration"):
            load_checkpoint(self.path, TrainingConfig("cfr_plus"))

    def test_invalid_checkpoint_rejected(self):
        config = TrainingConfig("chance_sampling", seed=1)
        save_checkpoint(self.path, CFRTrainer(config))
        good = json.loads(self.path.read_text())
        bad = ({"format_version": 2}, {"action_order": ["b", "p"]}, {"iterations": True},
               {"state_visits": 1}, {"regrets": {}}, {"rng_state": None},
               {"rng_state": [3, [0]*625, None]},
               {"regrets": dict(good["regrets"], **{"0:J:-": [10**400, 1]})},
               {"strategy_sum": dict(good["strategy_sum"], **{"0:J:-": [1e308, 1e308]})},
               {"strategy_sum": dict(good["strategy_sum"], **{"0:J:-": [-1, 1]})},
               {"config": dict(asdict(config), averaging_delay=1)})
        for change in bad:
            write_json(self.path, dict(good, **change))
            with self.assertRaises(ValueError):
                load_checkpoint(self.path)

    def test_failed_replacement_keeps_last_complete_checkpoint(self):
        trainer = CFRTrainer()
        save_checkpoint(self.path, trainer)
        before = self.path.read_bytes()
        trainer.step()
        with patch("poker_lab.storage.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_checkpoint(self.path, trainer)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertEqual(load_checkpoint(self.path).iterations, 0)

    def test_interrupted_alternating_update_cannot_be_saved_or_reused(self):
        trainer = CFRTrainer(TrainingConfig("cfr_plus"))
        trainer.train(4)
        save_checkpoint(self.path, trainer)
        original = trainer._pass

        def interrupt(*args, **kwargs):
            original(*args, **kwargs)
            raise KeyboardInterrupt

        with patch.object(trainer, "_pass", side_effect=interrupt), self.assertRaises(KeyboardInterrupt):
            trainer.step()
        with self.assertRaises(ValueError):
            save_checkpoint(self.path, trainer)
        with self.assertRaises(ValueError):
            trainer.step()
        self.assertEqual(load_checkpoint(self.path).iterations, 4)
