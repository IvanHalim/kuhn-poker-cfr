"""Run with: python -m poker_lab --help"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from uuid import uuid4

from .cfr import ALGORITHMS, CFRTrainer, TrainingConfig
from .checkpoint import load_checkpoint, save_checkpoint
from .decision import analyze, describe_decision
from .evaluation import evaluate
from .experiments import compare, learning_curve
from .game import ACTIONS, CARDS, Observation, action_names, observations
from .session import SessionStopped, describe_history, play_hand, read_session
from .storage import write_json
from .strategy import Strategy, format_probability, load_model, save_model

DEFAULT_MODEL = Path(__file__).with_name("data") / "kuhn_cfr.json"


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return value


def distinct_paths(*paths):
    resolved = [Path(p).resolve() for p in paths if p is not None]
    if len(resolved) != len(set(resolved)):
        raise ValueError("Use distinct paths for the different input and output files.")


def print_metrics(metrics: dict) -> None:
    for label, value in metrics.items():
        print(f"{label:40s} {value:+.8f}")
    print("Units: net chips per hand. Exploitability = NashConv / 2; lower is better.")


def train_command(args: argparse.Namespace) -> None:
    began = perf_counter()
    mode = "resumed" if args.command == "resume" else "fresh"
    if mode == "resumed":
        distinct_paths(args.source, args.output, args.report)
        trainer = load_checkpoint(args.source)
        checkpoint = args.checkpoint or args.source
    else:
        trainer = CFRTrainer(TrainingConfig(args.algorithm, args.averaging_delay, args.seed))
        checkpoint = args.checkpoint
    distinct_paths(args.output, args.report, checkpoint)
    start, end = trainer.iterations, trainer.iterations + args.iterations
    print(f"{mode.capitalize()} {trainer.config.algorithm} training, iterations {start} to {end}.")
    records = []
    targets = range(start + args.report_every, end, args.report_every)
    for row in learning_curve(trainer, [*targets, end]):
        records.append(row)
        if checkpoint:
            save_checkpoint(checkpoint, trainer)
        print(f"{row['iterations']:>7} iterations | {row['state_visits']:>8} visited states | "
              f"exact exploitability, average {row['exploitability_chips']:.6f}, "
              f"current {row['current_exploitability_chips']:.6f}", flush=True)
    metrics = {key: value for key, value in records[-1].items()
               if key not in ("iterations", "state_visits", "training_seconds", "evaluation_seconds")
               and not key.startswith("current_")}
    save_model(args.output, trainer.average_strategy(), iterations=end, metrics=metrics,
               algorithm=trainer.config.algorithm)
    report = {
        "game": "kuhn", "algorithm": trainer.config.algorithm, "mode": mode,
        "config": asdict(trainer.config), "deterministic": trainer.rng is None,
        "python_version": sys.version.split()[0], "start_iteration": start, "iterations": end,
        "additional_iterations": args.iterations, "training_seconds": records[-1]["training_seconds"],
        "evaluation_seconds": records[-1]["evaluation_seconds"], "history": records,
        "elapsed_seconds": perf_counter() - began,
    }
    write_json(args.report, report)
    print(f"Saved model: {args.output}\nSaved training report: {args.report}")
    if checkpoint:
        print(f"Saved trainer checkpoint: {checkpoint}")


def evaluate_command(args: argparse.Namespace) -> None:
    distinct_paths(args.model, args.output)
    strategy, metadata = load_model(args.model)
    metrics = evaluate(strategy)
    print(f"Model: {args.model} ({metadata['iterations']} training iterations)")
    print_metrics(metrics)
    if args.output:
        write_json(args.output, metrics)


def strategy_command(args: argparse.Namespace) -> None:
    if args.checkpoint:
        trainer = load_checkpoint(args.checkpoint)
        print(f"{trainer.config.algorithm} after {trainer.iterations} iterations, {trainer.state_visits} visits")
        print("Information set | regrets | accumulated strategy sums | current policy | average policy")
        for obs in observations():
            node = trainer.nodes[obs.key]
            rows = (node.regrets, node.strategy_sum, node.current(), node.average())
            pairs = " | ".join(f"({left:.6g}, {right:.6g})" for left, right in rows)
            print(f"{obs.key:7s} {', '.join(action_names(obs.history)):11s} | {pairs}")
        return
    strategy, _ = load_model(args.model)
    print("Seat  Card  Public history              Action probabilities")
    for obs in observations():
        names = action_names(obs.history)
        probabilities = strategy.probabilities(obs)
        history = describe_history(obs.history)
        choices = ", ".join(f"{name} {format_probability(p)}" for name, p in zip(names, probabilities))
        print(f"{obs.player + 1:<5} {obs.card:<5} {history:<27} {choices}")


def play_command(args: argparse.Namespace) -> None:
    strategy, metadata = load_model(args.model)
    deal_rng = random.Random(args.seed)
    bot_rng = random.Random(None if args.seed is None else args.seed + 1)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = Path(args.log) if args.log else Path("replays") / f"session_{timestamp}_{uuid4().hex[:6]}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "kind": "session", "format_version": 1, "game": "kuhn", "seed": args.seed,
        "model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
        "training_iterations": metadata["iterations"], "probabilities": strategy.to_dict(),
    }
    print("KUHN POKER TRAINER\nJ < Q < K. Each player antes 1 chip. One bet of 1 chip; no raises.")
    print("p = check/fold, b = bet/call. Type ? for strategy guidance, q to finish.")
    print("Cards are revealed after every completed practice hand, including folds.")
    print(f"Replay: {log_path}")
    total = completed = 0

    def choose(observation):
        names = action_names(observation.history)
        print(f"Your card: {observation.card}. {describe_history(observation.history)}")
        while True:
            try:
                raw = input(f"Your move [p={names[0]}, b={names[1]}, ?=hint, q=quit]: ").strip().lower()
            except EOFError as exc:
                raise SessionStopped from exc
            if raw == "q":
                raise SessionStopped
            if raw == "?":
                print("Opponent follows the loaded policy. Your later decisions follow its continuation.")
                print("\n".join(describe_decision(analyze(observation, strategy, strategy))))
                continue
            if raw in ACTIONS:
                return raw
            if raw in names:
                return ACTIONS[names.index(raw)]
            print("Enter p, b, a displayed action name, ?, or q.")

    def on_bot(turn, action):
        print("AI: " + action_names(turn.history)[ACTIONS.index(action)])

    # Exclusive creation protects previous sessions when a custom filename is reused.
    with log_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(header, allow_nan=False) + "\n")
        stream.flush()
        try:
            for number in range(1, args.hands + 1):
                cards = tuple(deal_rng.sample(CARDS, 2))
                seat = (number - 1) % 2 if args.seat == "alternate" else (0 if args.seat == "first" else 1)
                print(f"\nHand {number}/{args.hands}. You are seat {seat + 1}; your card is {cards[seat]}.")
                record = play_hand(cards, seat, strategy, bot_rng, choose, on_bot)
                record["number"] = number
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                completed += 1
                total += record["human_net_chips"]
                print(f"Reveal: seat 1 {cards[0]}, seat 2 {cards[1]}. "
                      f"Your net: {record['human_net_chips']:+d}; session: {total:+d} chips.")
        except (SessionStopped, KeyboardInterrupt):
            print("\nSession ended. The unfinished hand was not scored or saved.")
    hand_word = "hand" if completed == 1 else "hands"
    print(f"Completed {completed} {hand_word}. Net result: {total:+d} chips. Saved: {log_path}")


def replay_command(args: argparse.Namespace) -> None:
    strategy, hands = read_session(args.path)
    print("Human decisions use the saved opponent policy and its continuation for later human moves.")
    print("Values condition on your card and the actions visible at that turn.")
    counts = defaultdict(Counter)
    total = 0
    for number, hand in enumerate(hands, start=1):
        seat = hand["human_seat"]
        print(f"\nHand {number}, human seat {seat + 1}, your card {hand['cards'][seat]}")
        history = ""
        for action in hand["actions"]:
            player = len(history) % 2
            label = action_names(history)[ACTIONS.index(action)]
            who = "Human" if player == seat else "AI"
            print(f"  {who} (seat {player + 1}): {label}")
            if player == seat:
                observation = Observation(seat, hand["cards"][seat], history)
                decision = analyze(observation, strategy, strategy)
                counts[observation][action] += 1
                for line in describe_decision(decision):
                    print(f"    {line}")
                gap = decision.gap(action)
                if gap is not None:
                    print(f"    Best local value minus chosen value: {gap:.6f} chip.")
            history += action
        total += hand["human_net_chips"]
        print(f"  Reveal: {hand['cards']}. Human net: {hand['human_net_chips']:+d}")
    hand_word = "hand" if len(hands) == 1 else "hands"
    print(f"\n{len(hands)} completed {hand_word}; human net {total:+d} chips.")
    print("Human decisions grouped by information set (saved opponent and continuation)")
    for obs in observations():
        if obs not in counts:
            continue
        decisions = counts[obs]
        count = sum(decisions.values())
        analysis = analyze(obs, strategy, strategy)
        frequencies = ", ".join(f"{name} {decisions[a]}" for a, name in zip(ACTIONS, action_names(obs.history)))
        if analysis.action_values is None:
            values = "undefined (zero opponent likelihood)"
        else:
            gap = sum(decisions[a] * analysis.gap(a) for a in ACTIONS) / count
            values = (f"EVs {analysis.action_values[0]:+.6f}, {analysis.action_values[1]:+.6f}; "
                      f"mean chosen gap {gap:.6f} chip")
        decision_word = "decision" if count == 1 else "decisions"
        print(f"  {obs.key} | {count} {decision_word} | {frequencies} | {values}")
    print("Each gap compares two actions at one observation. Whole-policy exploitability uses both best responses.")
    print("A rare move can tie the popular move. A hand result is one draw from these conditional outcomes.")


def named_policy(source):
    if source == "equilibrium":
        return Strategy.equilibrium()
    if source == "uniform":
        return Strategy.uniform()
    return load_model(DEFAULT_MODEL if source == "bundled" else source)[0]


def analyze_command(args: argparse.Namespace) -> None:
    history = "" if args.history == "-" else args.history
    observation = Observation(len(history) % 2, args.card, history)
    opponent = named_policy(args.opponent)
    continuation = named_policy(args.continuation) if args.continuation else opponent
    print(f"Seat {observation.player + 1}, card {observation.card}. {describe_history(history)}")
    print(f"Opponent: {args.opponent}. Your later continuation: {args.continuation or args.opponent}.")
    print("\n".join(describe_decision(analyze(observation, opponent, continuation))))


def compare_command(args: argparse.Namespace) -> None:
    config = (Path(__file__).with_name("configs") / f"{args.config}.json"
              if args.config in ("fast", "long") else Path(args.config))
    distinct_paths(config, args.output)
    result = compare(config)
    write_json(args.output, result)
    print("Exact exploitability at the final matched state-visit budget")
    for row in result["summary"]:
        if row["state_visits"] == result["config"]["state_visit_budgets"][-1]:
            average = row["exploitability_chips"]
            print(f"{row['algorithm']:16s} {row['runs']} run(s) | average policy {average['mean']:.6f} "
                  f"[{average['min']:.6f}, {average['max']:.6f}] | "
                  f"current {row['current_exploitability_chips']['mean']:.6f} | "
                  f"training {row['training_seconds']['mean']:.3f}s | "
                  f"evaluation {row['evaluation_seconds']['mean']:.3f}s")
    print(f"Saved learning curves and seed summaries: {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kuhn poker learning and decision laboratory")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Start a fresh tabular training run")
    train.add_argument("--algorithm", choices=ALGORITHMS, default="full_tree_cfr")
    train.add_argument("--averaging-delay", type=int, default=0, help="CFR+ linear averaging delay")
    train.add_argument("--seed", type=int, help="Chance sampling RNG seed")
    resume = commands.add_parser("resume", help="Continue from a versioned trainer checkpoint",
                                 description="Restore the saved algorithm, delay and RNG state. "
                                             "--iterations adds rounds to the checkpoint count.")
    resume.add_argument("source", type=Path)
    for training in (train, resume):
        training.add_argument("--iterations", type=positive_int, default=20000,
                              help="Number of additional complete iterations")
        training.add_argument("--report-every", type=positive_int, default=2000)
        training.add_argument("--output", type=Path, default=Path("models/kuhn_custom.json"))
        training.add_argument("--report", type=Path, default=Path("reports/training.json"))
        training.add_argument("--checkpoint", type=Path, help="Save on each report boundary "
                              "(resume defaults to updating its source)")
        training.set_defaults(func=train_command)
    comparison = commands.add_parser("compare", help="Compare algorithms at matched state-visit budgets")
    comparison.add_argument("--config", default="fast", help="fast, long or the path to a budget JSON file")
    comparison.add_argument("--output", type=Path, default=Path("reports/comparison.json"))
    comparison.set_defaults(func=compare_command)
    analysis = commands.add_parser("analyze", help="Compute beliefs and values from one observation")
    analysis.add_argument("--card", choices=CARDS, required=True)
    analysis.add_argument("--history", choices=("-", "p", "b", "pb"), default="-")
    analysis.add_argument("--opponent", default="bundled", help="bundled, equilibrium, uniform or policy path")
    analysis.add_argument("--continuation", help="Your future policy, same choices. Defaults to opponent.")
    analysis.set_defaults(func=analyze_command)
    ev = commands.add_parser("evaluate", help="Compute exact expected value and exploitability")
    ev.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ev.add_argument("--output", type=Path)
    ev.set_defaults(func=evaluate_command)
    play = commands.add_parser("play", help="Play against the bundled or a custom agent")
    play.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    play.add_argument("--hands", type=positive_int, default=10)
    play.add_argument("--seat", choices=("alternate", "first", "second"), default="alternate")
    play.add_argument("--seed", type=int, help="Optional reproducible deal and agent sampling")
    play.add_argument("--log", type=Path, help="New JSONL path; existing files are never overwritten")
    play.set_defaults(func=play_command)
    inspect = commands.add_parser("strategy", help="Display all 12 information sets")
    source = inspect.add_mutually_exclusive_group()
    source.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    source.add_argument("--checkpoint", type=Path, help="Show regrets, strategy sums and both policies")
    inspect.set_defaults(func=strategy_command)
    replay = commands.add_parser("replay", help="Review a saved session and its policy snapshot")
    replay.add_argument("path", type=Path)
    replay.set_defaults(func=replay_command)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
