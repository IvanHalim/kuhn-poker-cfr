"""Cross-check the tree evaluator with a 64 x 64 strategic-form game.

Run from the project root with python -m tools.verify_normal_form [--lp].
The optional minimax LP requires SciPy. Matrix construction uses only ranks,
betting choices and chip stakes, independent of State and the CFR traversal.
"""

import argparse
from itertools import permutations, product
from math import prod
import json
from pathlib import Path
import random

from poker_lab.evaluation import evaluate
from poker_lab.strategy import Strategy, load_model


PLANS = tuple(product((0, 1), repeat=6))
DEALS = tuple(permutations(range(3), 2))


def matrix_entry(first, second):
    total = 0
    for i, j in DEALS:
        showdown = 1 if i > j else -1
        if first[i]:  # Opening bet. The second seat can call or fold.
            total += 2 * showdown if second[3 + j] else 1
        elif second[j]:  # Check, bet. The first seat can call or fold.
            total += 2 * showdown if first[3 + i] else -1
        else:
            total += showdown
    return total / 6


def plan_weights(strategy, seat):
    histories = ("-", "pb") if seat == 0 else ("p", "b")
    rows = [strategy.table[f"{seat}:{card}:{h}"] for h in histories for card in "JQK"]
    return [prod(row[move] for row, move in zip(rows, plan)) for plan in PLANS]


def compare(matrix, strategy):
    first, second = (plan_weights(strategy, seat) for seat in (0, 1))
    vs_second = [sum(a * q for a, q in zip(row, second)) for row in matrix]
    vs_first = [sum(a * p for a, p in zip(col, first)) for col in zip(*matrix)]
    br0, br1 = max(vs_second), -min(vs_first)
    ev = sum(p * u for p, u in zip(first, vs_second))
    expected = (ev, br0, br1, br0 + br1, (br0 + br1) / 2)
    keys = ("self_play_first_seat_chips", "best_response_first_seat_chips",
            "best_response_second_seat_chips", "nash_conv_chips", "exploitability_chips")
    observed = evaluate(strategy)
    error = max(abs(value - observed[key]) for key, value in zip(keys, expected))
    if error > 1e-12:
        raise AssertionError(f"Tree and normal form disagree by {error}")
    return error


def solve_lp(matrix):
    import numpy as np
    from scipy.optimize import linprog

    def maximin(payoffs):
        n, m = payoffs.shape
        result = linprog([0] * n + [-1],
                         A_ub=np.column_stack((-payoffs.T, np.ones(m))), b_ub=np.zeros(m),
                         A_eq=[[1] * n + [0]], b_eq=[1],
                         bounds=[(0, None)] * n + [(None, None)], method="highs")
        if not result.success:
            raise RuntimeError(result.message)
        return result.x[:-1]

    a = np.array(matrix)
    p, q = maximin(a), maximin(-a.T)
    lower, upper = float(min(p @ a)), float(max(a @ q))
    if max(abs(lower + 1/18), abs(upper + 1/18), abs(upper - lower)) > 1e-10:
        raise AssertionError((lower, upper))
    return {"first_seat_lower_bound": lower, "first_seat_upper_bound": upper}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("poker_lab/data/kuhn_cfr.json"))
    parser.add_argument("--lp", action="store_true")
    args = parser.parse_args()
    matrix = [[matrix_entry(p, q) for q in PLANS] for p in PLANS]
    uniform = Strategy.uniform()
    rng = random.Random(57)
    table = {}
    for key in uniform.table:
        p = rng.random()
        table[key] = (p, 1-p)
    profiles = {"uniform": uniform, "analytic": Strategy.equilibrium(),
                "asymmetric": Strategy(table), "model": load_model(args.model)[0]}
    result = {"matrix_shape": [64, 64], "max_absolute_error":
              {name: compare(matrix, strategy) for name, strategy in profiles.items()}}
    if args.lp:
        result.update(solve_lp(matrix))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
