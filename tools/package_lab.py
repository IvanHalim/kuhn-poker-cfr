"""Build the shareable source ZIP from the lab's distribution files."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "kuhn-poker-cfr-lab.zip"
PATTERNS = (
    ".gitattributes", ".gitignore", "README.md", "IMPROVEMENT_REPORT.md", "MANIFEST.in",
    "pyproject.toml", "Build_Poker_AI_Step_by_Step.ipynb",
    "poker_lab/*.py", "poker_lab/data/kuhn_cfr.json", "poker_lab/configs/fast.json",
    "poker_lab/configs/long.json", "tools/*.py", "tests/*.py", "examples/sample_session.jsonl",
    "examples/interrupted_session.jsonl", "examples/policies/cfr_plus.json",
    "examples/policies/chance_seed7.json", "examples/checkpoints/chance_seed7_12000.json",
    "benchmarks/reference_training.json", "benchmarks/comparison_fast.json",
    "benchmarks/comparison_long.json", "benchmarks/normal_form.json",
    "benchmarks/notebook_validation.json", "benchmarks/learning_comparison.png",
)


def main():
    files = []
    for pattern in PATTERNS:
        matches = list(ROOT.glob(pattern))
        if not matches or any(p.is_symlink() or not p.is_file() for p in matches):
            raise ValueError(f"Missing or unexpected distribution file matching {pattern}")
        files.extend(matches)
    OUTPUT.parent.mkdir(exist_ok=True)
    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(files):
            name = "kuhn-poker-cfr/" + path.relative_to(ROOT).as_posix()
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(OUTPUT) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Unreadable member {bad}")
    print(f"{OUTPUT.name}: {len(files)} files, {OUTPUT.stat().st_size} bytes")
    print(f"SHA-256 {sha256(OUTPUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
