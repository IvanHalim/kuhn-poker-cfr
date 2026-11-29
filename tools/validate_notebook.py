"""Execute the lesson in fresh IPython processes, without a notebook server.

Requires nbformat and IPython (normally present in a Jupyter installation).
Matplotlib is optional. Use --write-outputs to save the executed notebook.
This validates cell execution, not a browser UI or Jupyter kernel transport.
"""

import argparse
from pathlib import Path
import json
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = PROJECT / "Build_Poker_AI_Step_by_Step.ipynb"


def worker(mode, write_outputs):
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    try:
        import matplotlib
    except ImportError:
        pass
    else:
        matplotlib.use("module://matplotlib_inline.backend_inline")
        from matplotlib_inline.backend_inline import configure_inline_support
        configure_inline_support(shell, "inline")

    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    text_outputs = []
    code_count = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        error = result.error_before_exec or result.error_in_exec
        if error:
            raise RuntimeError(f"Notebook cell {index + 1} failed: {error}\n{captured.stdout}\n{captured.stderr}")
        cell.execution_count = result.execution_count
        cell.outputs = []
        for name, text in (("stdout", captured.stdout), ("stderr", captured.stderr)):
            if text:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
                text_outputs.append(text)
        for output in captured.outputs:
            cell.outputs.append(nbformat.v4.new_output("display_data", data=output.data,
                                                       metadata=output.metadata))
        code_count += 1
    all_text = "\n".join(text_outputs)
    required = ("Package cross-check passed" if mode == "project"
                else "Standalone notebook: package cross-check skipped")
    assert required in all_text, f"Expected execution path was not reached: {required}"

    # Exercise the actual keyboard callback in addition to the default scripted demo.
    keyboard_checks = '''
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

with redirect_stdout(StringIO()), patch('builtins.input', side_effect=['invalid', '?'] + ['p'] * 20):
    keyboard_records = play_session(learned_policy, hands=4, seed=3)
assert len(keyboard_records) == 4
assert {row['human_seat'] for row in keyboard_records} == {0, 1}
with redirect_stdout(StringIO()), patch('builtins.input', return_value='q'):
    stopped = play_session(learned_policy, hands=2, seed=3)
assert stopped == []
for row in keyboard_records:
    assert payoff(row['cards'], ''.join(row['actions']), row['human_seat']) == row['human_net_chips']
'''
    with capture_output() as captured:
        result = shell.run_cell(keyboard_checks, store_history=False)
    error = result.error_before_exec or result.error_in_exec
    if error:
        raise RuntimeError(f"Keyboard checks failed: {error}\n{captured.stdout}")

    nbformat.validate(notebook)
    if write_outputs:
        nbformat.write(notebook, NOTEBOOK)
    plots = sum("image/png" in output.get("data", {}) for cell in notebook.cells
                if cell.cell_type == "code" for output in cell.outputs)
    return {
        "mode": mode, "status": "passed", "code_cells": code_count,
        "markdown_cells": sum(cell.cell_type == "markdown" for cell in notebook.cells),
        "embedded_plots": plots, "keyboard_input_checks": "passed",
        "execution_method": "fresh IPython process; no Jupyter server or kernel transport",
        "python_version": sys.version.split()[0], "nbformat_version": nbformat.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-outputs", action="store_true")
    parser.add_argument("--worker", choices=("project", "standalone"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.write_outputs)))
        return

    reports = []
    with tempfile.TemporaryDirectory(prefix="standalone_poker_lesson_") as directory:
        for mode, cwd in (("project", PROJECT), ("standalone", Path(directory))):
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode]
            if mode == "project" and args.write_outputs:
                command.append("--write-outputs")
            result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=180)
            if result.returncode:
                raise RuntimeError(f"{mode} execution failed:\n{result.stdout}\n{result.stderr}")
            report = json.loads(result.stdout)
            reports.append(report)
            print(f"{mode}: {report['code_cells']} code cells and keyboard checks passed.", flush=True)
    destination = PROJECT / "benchmarks" / "notebook_validation.json"
    destination.write_text(json.dumps({"notebook": NOTEBOOK.name, "runs": reports}, indent=2) + "\n")
    print(f"Saved validation report: {destination}")


if __name__ == "__main__":
    main()
