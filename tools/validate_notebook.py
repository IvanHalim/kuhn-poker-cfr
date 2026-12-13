"""Execute the lesson in fresh IPython processes. Optionally run real Jupyter kernels.

Requires nbformat and IPython (normally present in a Jupyter installation).
Matplotlib is optional. Use --write-outputs to save the executed notebook.
Use --kernel with nbclient and ipykernel installed for a second Run All in each mode.
"""

import argparse
from pathlib import Path
import json
import os
import shutil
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

    lesson_path = Path.cwd() / NOTEBOOK.name
    if mode == "standalone":
        sys.modules["poker_lab"] = None  # Prove independence even in an installed environment.
    notebook = nbformat.read(lesson_path, as_version=4)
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

with redirect_stdout(StringIO()) as output, patch('builtins.input', side_effect=['invalid', '?'] + ['p'] * 20):
    keyboard_records = play_session(learned_policy, hands=4, seed=3)
assert "Posterior:" in output.getvalue() and "Actor's expected net chips:" in output.getvalue()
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
        notebook.metadata.language_info.version = sys.version.split()[0]
        nbformat.write(notebook, lesson_path)
    plots = sum("image/png" in output.get("data", {}) for cell in notebook.cells
                if cell.cell_type == "code" for output in cell.outputs)
    return {
        "mode": mode, "status": "passed", "code_cells": code_count,
        "markdown_cells": sum(cell.cell_type == "markdown" for cell in notebook.cells),
        "embedded_plots": plots, "keyboard_input_checks": "passed",
        "execution_method": "fresh IPython process with keyboard checks",
        "python_version": sys.version.split()[0], "nbformat_version": nbformat.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-outputs", action="store_true")
    parser.add_argument("--kernel", action="store_true", help="Also execute in two clean Jupyter kernels")
    parser.add_argument("--worker", choices=("project", "standalone"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.write_outputs)))
        return

    reports = []
    with tempfile.TemporaryDirectory(prefix="kuhn_lesson_") as directory:
        root = Path(directory)
        for mode in ("project", "standalone"):
            cwd = root / mode
            cwd.mkdir()
            shutil.copy2(NOTEBOOK, cwd / NOTEBOOK.name)
            if mode == "project":
                shutil.copytree(PROJECT / "poker_lab", cwd / "poker_lab",
                                ignore=shutil.ignore_patterns("__pycache__"))
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", mode]
            if mode == "project" and args.write_outputs:
                command.append("--write-outputs")
            env = dict(os.environ, IPYTHONDIR=str(root / ("ipython_" + mode)))
            env.pop("PYTHONPATH", None)
            result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
            if result.returncode:
                raise RuntimeError(f"{mode} execution failed:\n{result.stdout}\n{result.stderr}")
            report = json.loads(result.stdout)
            reports.append(report)
            print(f"{mode}: {report['code_cells']} code cells and keyboard checks passed.", flush=True)
            if args.kernel:
                import nbformat
                from nbclient import NotebookClient

                # A second clean directory starts without the first runner's exports.
                kernel_dir = root / ("kernel_" + mode)
                kernel_dir.mkdir()
                if mode == "project":
                    shutil.copytree(cwd / "poker_lab", kernel_dir / "poker_lab")
                shutil.copy2(NOTEBOOK, kernel_dir / NOTEBOOK.name)
                book = nbformat.read(kernel_dir / NOTEBOOK.name, as_version=4)
                for cell in book.cells:
                    if cell.cell_type == "code":
                        cell.outputs = []
                        cell.execution_count = None
                executed = NotebookClient(book, kernel_name="python3", timeout=120).execute(
                    cwd=str(kernel_dir), env=env)
                nbformat.validate(executed)
                code = [c for c in executed.cells if c.cell_type == "code"]
                assert len(code) == report["code_cells"] and all(c.execution_count for c in code)
                transcript = "".join(o.get("text", "") for c in code for o in c.outputs)
                marker = "Package cross-check passed" if mode == "project" else "Standalone notebook:"
                assert marker in transcript
                report["jupyter_kernel"] = {"status": "passed", "code_cells": len(code),
                                           "python_version": executed.metadata.language_info.version}
                print(f"{mode}: Jupyter kernel Run All passed.", flush=True)
        if args.write_outputs:
            shutil.copyfile(root / "project" / NOTEBOOK.name, NOTEBOOK)
    destination = PROJECT / "benchmarks" / "notebook_validation.json"
    destination.write_text(json.dumps({"notebook": NOTEBOOK.name, "runs": reports}, indent=2) + "\n")
    print(f"Saved validation report: {destination}")


if __name__ == "__main__":
    main()
