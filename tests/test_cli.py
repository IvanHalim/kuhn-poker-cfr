import json
import os
from pathlib import Path
import signal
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
                     ("evaluate", "--model", str(self.model), "--output", str(self.model)),
                     ("train", "--output", str(self.model), "--report", str(self.model))):
            result = self.run_cli(*args)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn("Traceback", result.stderr)
        self.model.write_text("[]")
        result = self.run_cli("evaluate", "--model", self.model)
        self.assertEqual(result.returncode, 2)
        self.assertNotIn("Traceback", result.stderr)

    def test_fresh_and_resumed_cli_restore_seeded_optimizer(self):
        checkpoint = self.directory / "trainer.json"
        output, report = self.directory / "trained.json", self.directory / "history.json"
        files = ("--output", output, "--report", report)
        sampled = ("--algorithm", "chance_sampling", "--seed", 7)
        fresh = self.run_cli("train", *sampled, "--iterations", 11, "--checkpoint", checkpoint, *files)
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertEqual(json.loads(report.read_text())["mode"], "fresh")
        inspected = self.run_cli("strategy", "--checkpoint", checkpoint)
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        self.assertIn("regrets | accumulated strategy sums", inspected.stdout)
        result = self.run_cli("resume", checkpoint, "--iterations", 14, *files)
        self.assertEqual(result.returncode, 0, result.stderr)
        history = json.loads(report.read_text())
        self.assertEqual((history["mode"], history["start_iteration"], history["iterations"]), ("resumed", 11, 25))
        self.assertEqual(history["history"][-1]["state_visits"], 225)
        resumed = output.read_bytes(), checkpoint.read_bytes()
        fresh = self.run_cli("train", *sampled, "--iterations", 25, "--checkpoint", checkpoint, *files)
        self.assertEqual(fresh.returncode, 0, fresh.stderr)
        self.assertEqual((output.read_bytes(), checkpoint.read_bytes()), resumed)
        collision = self.run_cli("resume", checkpoint, "--output", checkpoint, "--report", report)
        self.assertEqual(collision.returncode, 2)
        self.assertEqual(checkpoint.read_bytes(), resumed[1])
        self.assertEqual(self.run_cli("resume", output, *files).returncode, 2)

    def test_analyze_and_replay_keep_revealed_cards_out_of_values(self):
        result = self.run_cli("analyze", "--card", "Q", "--history", "b", "--opponent", "equilibrium")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("J 25.00%, K 75.00%", result.stdout)
        self.assertIn("fold -1.000000, call -1.000000", result.stdout)
        log = self.directory / "changed-deals.jsonl"
        header = {"kind": "session", "game": "kuhn", "format_version": 1,
                  "probabilities": Strategy.equilibrium().to_dict()}
        hands = [dict(kind="hand", cards=[rank, "Q"], actions=["b", "b"], human_seat=1,
                      human_net_chips=gain) for rank, gain in (("J", 2), ("K", -2))]
        log.write_text("\n".join(json.dumps(row) for row in [header, *hands]))
        replay = self.run_cli("replay", log)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertEqual(replay.stdout.count("fold -1.000000, call -1.000000"), 2)
        self.assertIn("1:Q:b | 2 decisions | fold 0, call 2", replay.stdout)
        self.assertIn("mean chosen gap 0.000000", replay.stdout)

    def test_saved_completed_hand_survives_next_hand_eof(self):
        log = self.directory / "partial.jsonl"
        result = self.run_cli("play", "--seat", "first", "--seed", 3, "--log", log,
                              "--hands", 3, input_text="?\nb\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Posterior:", result.stdout)
        self.assertIn("Completed 1 hand.", result.stdout)
        self.assertEqual(len(log.read_text().splitlines()), 2)
        self.assertIn("1 completed hand;", self.run_cli("replay", log).stdout)

    def test_compare_uses_matched_work_and_only_samples_stochastic_seeds(self):
        spec, output = self.directory / "fast.json", self.directory / "comparison.json"
        spec.write_text(json.dumps({"state_visit_budgets": [108, 216], "sample_seeds": [2, 3],
                                    "averaging_delay": 0}))
        result = self.run_cli("compare", "--config", spec, "--output", output)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(output.read_text())
        self.assertEqual([r["config"]["seed"] for r in data["runs"]], [None, None, 2, 3])
        for run in data["runs"]:
            self.assertEqual([r["state_visits"] for r in run["history"]], [0, 108, 216])
            self.assertGreater(run["peak_traced_bytes_20_steps"], 0)
        self.assertEqual(data["summary"][-1]["runs"], 2)
        self.assertIsNone(data["summary"][0]["exploitability_chips"]["sample_sd"])

    @unittest.skipUnless(os.name == "posix", "This integration check delivers POSIX SIGINT.")
    def test_interrupted_training_resumes_from_a_completed_boundary(self):
        checkpoint = self.directory / "periodic.json"
        output, report = self.directory / "model.json", self.directory / "report.json"
        files = ("--output", str(output), "--report", str(report))
        sampled = ("--algorithm", "chance_sampling", "--seed", "17")
        command = [sys.executable, "-m", "poker_lab", "train", *sampled, "--iterations", "100000",
                   "--report-every", "500", "--checkpoint", str(checkpoint), *files]
        with subprocess.Popen(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as process:
            for line in process.stdout:
                if line.lstrip().startswith("500 iterations |"):
                    process.send_signal(signal.SIGINT)
                    break
            _, errors = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 130, errors)
        boundary = json.loads(checkpoint.read_text())["iterations"]
        self.assertGreaterEqual(boundary, 500)
        self.assertEqual(boundary % 500, 0)
        result = self.run_cli("resume", checkpoint, "--iterations", 37, *files)
        self.assertEqual(result.returncode, 0, result.stderr)
        resumed = checkpoint.read_bytes()
        result = self.run_cli("train", *sampled, "--iterations", boundary + 37,
                              "--checkpoint", checkpoint, *files)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(checkpoint.read_bytes(), resumed)


if __name__ == "__main__":
    unittest.main()
