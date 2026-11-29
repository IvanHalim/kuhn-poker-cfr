"""Run with: python -m poker_lab --help"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from uuid import uuid4

from .cfr import CFRTrainer
from .evaluation import evaluate
from .game import ACTIONS, CARDS, State, action_names, observations
from .session import SessionStopped, describe_history, play_hand, read_session
from .strategy import load_model, save_model

DEFAULT_MODEL = Path(__file__).with_name("data") / "kuhn_cfr.json"


def positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return value


def write_json(path: str | Path, data: dict) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def print_metrics(metrics: dict) -> None:
    for label, value in metrics.items():
        print(f"{label:40s} {value:+.8f}")
    print("Units: net chips per hand. Exploitability = NashConv / 2; lower is better.")


def train_command(args: argparse.Namespace) -> None:
    if args.output.resolve() == args.report.resolve():
        raise ValueError("Model and training report need different output paths.")
    trainer = CFRTrainer()
    started = perf_counter()
    records = [{"iterations": 0, **evaluate(trainer.average_strategy())}]
    interval = args.report_every
    for count in range(1, args.iterations + 1):
        trainer.step()
        if count % interval == 0 or count == args.iterations:
            metrics = evaluate(trainer.average_strategy())
            records.append({"iterations": count, **metrics})
            print(f"{count:>7} iterations | exploitability {metrics['exploitability_chips']:.6f} | "
                  f"first-seat self-play value {metrics['self_play_first_seat_chips']:+.6f}", flush=True)
    metrics = evaluate(trainer.average_strategy())
    save_model(args.output, trainer.average_strategy(), iterations=trainer.iterations, metrics=metrics)
    report = {
        "game": "kuhn", "algorithm": "full_tree_cfr", "deterministic": True,
        "python_version": sys.version.split()[0], "iterations": trainer.iterations,
        "elapsed_seconds": perf_counter() - started, "history": records,
        "notes": "Exact enumeration of all deals and all information-set-constrained pure best responses.",
    }
    write_json(args.report, report)
    print(f"Saved model: {args.output}\nSaved training report: {args.report}")


def evaluate_command(args: argparse.Namespace) -> None:
    strategy, metadata = load_model(args.model)
    metrics = evaluate(strategy)
    print(f"Model: {args.model} ({metadata['iterations']} training iterations)")
    print_metrics(metrics)
    if args.output:
        write_json(args.output, metrics)


def strategy_command(args: argparse.Namespace) -> None:
    strategy, _ = load_model(args.model)
    print("Seat  Card  Public history              Action probabilities")
    for obs in observations():
        names = action_names(obs.history)
        probabilities = strategy.probabilities(obs)
        history = describe_history(obs.history)
        choices = ", ".join(f"{name} {probability:.1%}" for name, probability in zip(names, probabilities))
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
                probabilities = strategy.probabilities(observation)
                print("Reference policy: " + ", ".join(f"{name} {p:.1%}" for name, p in zip(names, probabilities)))
                print("These are mixed-strategy frequencies, not a guarantee for this hand.")
                continue
            if raw in ACTIONS:
                return raw
            if raw in names:
                return ACTIONS[names.index(raw)]
            print("Enter p, b, a displayed action name, ?, or q.")

    def on_bot(observation, action):
        print("AI: " + action_names(observation.history)[ACTIONS.index(action)])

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
    print(f"Completed {completed} hands. Net result: {total:+d} chips. Saved: {log_path}")


def replay_command(args: argparse.Namespace) -> None:
    strategy, hands = read_session(args.path)
    total = 0
    for number, hand in enumerate(hands, start=1):
        cards = tuple(hand["cards"])
        seat = hand["human_seat"]
        print(f"\nHand {number}: seat 1 {cards[0]}, seat 2 {cards[1]}; human seat {seat + 1}")
        state = State(cards)
        for action in hand["actions"]:
            observation = state.observe()
            names = action_names(state.history)
            label = names[ACTIONS.index(action)]
            who = "Human" if state.player == seat else "AI"
            print(f"  {who} (seat {state.player + 1}): {label}")
            if state.player == seat:
                probabilities = strategy.probabilities(observation)
                print("    Reference policy: " + ", ".join(f"{name} {p:.1%}" for name, p in zip(names, probabilities)))
            state = state.apply(action)
        total += hand["human_net_chips"]
        print(f"  Human net: {hand['human_net_chips']:+d}")
    print(f"\n{len(hands)} completed hands; human net {total:+d} chips.")
    print("Reference frequencies use the saved policy and public history plus the player's card.")
    print("A low-frequency action is not automatically a mistake; this report does not estimate decision loss.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kuhn poker: train, play, replay and evaluate a CFR agent.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a deterministic CFR policy from scratch")
    train.add_argument("--iterations", type=positive_int, default=20000)
    train.add_argument("--report-every", type=positive_int, default=2000)
    train.add_argument("--output", type=Path, default=Path("models/kuhn_custom.json"))
    train.add_argument("--report", type=Path, default=Path("reports/training.json"))
    train.set_defaults(func=train_command)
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
    inspect.add_argument("--model", type=Path, default=DEFAULT_MODEL)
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
