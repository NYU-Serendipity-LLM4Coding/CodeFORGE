# runner/dataset_stats.py
import argparse, json, pathlib, statistics, sys

HERE = pathlib.Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import ROOT  # Reuse the shared repository root constant.


def load_jsonl(path: pathlib.Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def stats_for_file(path: pathlib.Path, lang: str, split_name: str):
    tasks = list(load_jsonl(path))
    if not tasks:
        return None

    n_tasks = len(tasks)
    tests_counts = [len(t.get("tests", [])) for t in tasks]
    total_tests = sum(tests_counts)
    avg_tests = total_tests / n_tasks
    med_tests = statistics.median(tests_counts)

    return {
        "split": split_name,
        "lang": lang,
        "n_tasks": n_tasks,
        "total_tests": total_tests,
        "avg_tests": avg_tests,
        "med_tests": med_tests,
        "min_tests": min(tests_counts),
        "max_tests": max(tests_counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--langs",
        nargs="+",
        default=["Fortran", "COBOL", "Ada", "Octave", "Prolog", "Julia", "Lua", "Lisp", "OCaml", "D", "Tcl", "REXX"],
    )
    ap.add_argument(
        "--split",
        choices=["incoming", "benchmark", "both"],
        default="both",
        help="Summarize incoming, benchmark, or both (excluding unverified).",
    )
    ap.add_argument(
        "--include_unverified",
        action="store_true",
        help="Also include the unverified pool in the summary.",
    )
    ap.add_argument(
        "--out",
        default=str(ROOT / "meta" / "dataset_stats.csv"),
    )
    args = ap.parse_args()

    incoming_dir = ROOT / "data" / "incoming"
    bench_dir = ROOT / "benchmark"
    unv_dir = ROOT / "data" / "unverified_round3"

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "split,lang,n_tasks,total_tests,avg_tests,med_tests,min_tests,max_tests"
    ]

    # Aggregation buckets.
    split_agg = {}
    if args.split in ("incoming", "both"):
        split_agg["incoming"] = {"n_tasks": 0, "total_tests": 0}
    if args.split in ("benchmark", "both"):
        split_agg["benchmark"] = {"n_tasks": 0, "total_tests": 0}
    if args.include_unverified:
        split_agg["unverified"] = {"n_tasks": 0, "total_tests": 0}

    # Per-language totals across the requested splits.
    lang_agg = {lang: {"n_tasks": 0, "total_tests": 0} for lang in args.langs}

    def handle_split(split_name, base_dir):
        if split_name not in split_agg:
            return
        for lang in args.langs:
            path = base_dir / f"{lang}.jsonl"
            row = stats_for_file(path, lang, split_name)
            if row is None:
                continue

            # Write one detailed row per (split, language).
            lines.append(
                f"{row['split']},{row['lang']},{row['n_tasks']},"
                f"{row['total_tests']},{row['avg_tests']:.2f},{row['med_tests']},"
                f"{row['min_tests']},{row['max_tests']}"
            )

            # Update the split-level aggregate.
            split_agg[split_name]["n_tasks"] += row["n_tasks"]
            split_agg[split_name]["total_tests"] += row["total_tests"]

            # Update per-language totals.
            lang_agg[lang]["n_tasks"] += row["n_tasks"]
            lang_agg[lang]["total_tests"] += row["total_tests"]

    if args.split in ("incoming", "both"):
        handle_split("incoming", incoming_dir)
    if args.split in ("benchmark", "both"):
        handle_split("benchmark", bench_dir)
    if args.include_unverified:
        handle_split("unverified", unv_dir)

    # ALL-language total for each split.
    for split_name in ("incoming", "benchmark", "unverified"):
        if split_name not in split_agg:
            continue
        n_tasks = split_agg[split_name]["n_tasks"]
        if n_tasks == 0:
            continue
        total_tests = split_agg[split_name]["total_tests"]
        avg_tests = total_tests / n_tasks if n_tasks else 0.0
        lines.append(
            f"{split_name},ALL,{n_tasks},{total_tests},{avg_tests:.2f},,,"
        )

    # Total row per language.
    global_n = 0
    global_tests = 0
    for lang in args.langs:
        n_tasks = lang_agg[lang]["n_tasks"]
        if n_tasks == 0:
            continue
        total_tests = lang_agg[lang]["total_tests"]
        avg_tests = total_tests / n_tasks if n_tasks else 0.0
        lines.append(
            f"total,{lang},{n_tasks},{total_tests},{avg_tests:.2f},,,"
        )
        global_n += n_tasks
        global_tests += total_tests

    # Global total across all requested languages.
    if global_n > 0:
        avg_tests = global_tests / global_n
        lines.append(
            f"total,ALL,{global_n},{global_tests},{avg_tests:.2f},,,"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote stats to", out_path)


if __name__ == "__main__":
    main()
