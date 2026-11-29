import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from poker_lab.strategy import Strategy, save_model

ROOT = Path(__file__).resolve().parents[1]


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.model = self.directory / "reference.json"
        save_model(self.model, Strategy.equilibrium(), iterations=0)

    def tearDown(self):
        self.temp.cleanup()

    def run_cli(self, *args, input_text=""):
        return subprocess.run([sys.executable, "-m", "poker_lab", *map(str, args)],
                              input=input_text, text=True, capture_output=True, cwd=ROOT, timeout=30)

    def test_train_evaluate_and_strategy_commands(self):
        trained = self.directory / "trained.json"
        report = self.directory / "report.json"
        result = self.run_cli("train", "--iterations", 100, "--report-every", 50,
                              "--output", trained, "--report", report)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(trained.read_text())["iterations"], 100)
        self.assertEqual(len(json.loads(report.read_text())["history"]), 3)
        result = self.run_cli("evaluate", "--model", trained)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("exploitability_chips", result.stdout)
        result = self.run_cli("strategy", "--model", trained)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("check", result.stdout)

    def test_play_hint_invalid_input_and_replay(self):
        log = self.directory / "session.jsonl"
        result = self.run_cli("play", "--model", self.model, "--hands", 4, "--seed", 2,
                              "--log", log, input_text="invalid\n?\n" + "p\n" * 20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reference policy", result.stdout)
        self.assertIn("Completed 4 hands", result.stdout)
        self.assertEqual(len(log.read_text().splitlines()), 5)
        replay = self.run_cli("replay", log)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertIn("4 completed hands", replay.stdout)

    def test_quit_preserves_header_without_incomplete_hand(self):
        log = self.directory / "quit.jsonl"
        result = self.run_cli("play", "--model", self.model, "--log", log, input_text="q\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Completed 0 hands", result.stdout)
        self.assertEqual(len(log.read_text().splitlines()), 1)

    def test_eof_ends_session_cleanly(self):
        result = self.run_cli("play", "--model", self.model, "--log", self.directory / "eof.jsonl")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Completed 0 hands", result.stdout)

    def test_existing_replay_file_is_preserved(self):
        log = self.directory / "existing.jsonl"
        log.write_text("keep this")
        result = self.run_cli("play", "--model", self.model, "--log", log)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(log.read_text(), "keep this")

    def test_invalid_cli_configuration_and_model_are_clean_errors(self):
        for args in (("play", "--hands", "0"), ("train", "--iterations", "-2"),
                     ("train", "--output", str(self.model), "--report", str(self.model))):
            result = self.run_cli(*args)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)
        self.model.write_text("[]")
        result = self.run_cli("evaluate", "--model", self.model)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
