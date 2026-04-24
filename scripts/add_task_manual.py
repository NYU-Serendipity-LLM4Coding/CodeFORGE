# scripts/add_task_manual.py
import argparse, json, re, pathlib, sys
from utils import sanitize_code, task_fingerprint, append_fp_index

ROOT = pathlib.Path(__file__).resolve().parent.parent
INCOMING = ROOT / "data" / "incoming"
BENCHMARK = ROOT / "benchmark"
UNVERIFIED = ROOT / "data" / "unverified"

INCOMING.mkdir(parents=True, exist_ok=True)

def iter_existing_tasks(lang: str):
    """
    Iterate over tasks for the given language across incoming, benchmark,
    and unverified pools.

    This is used to:
      - detect duplicate fingerprints before appending a new task
      - find the largest existing task_id suffix for that language
    """
    paths = [
        INCOMING / f"{lang}.jsonl",
        BENCHMARK / f"{lang}.jsonl",
        UNVERIFIED / f"{lang}.jsonl",
    ]
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            # Be defensive and only consider records for the requested language.
            if obj.get("language") != lang:
                continue
            yield obj


def next_id(lang: str, fp: str):
    """
    Allocate the next task_id suffix for a language.

    The function scans incoming, benchmark, and unverified tasks for that
    language. If the fingerprint already exists, return None so the caller can
    treat it as a duplicate. Otherwise return max(existing suffix) + 1.

    This keeps task ids stable even if incoming is cleared between generation
    rounds, and it makes task_id-based deduplication in verify_passk safe.
    """
    max_num = 0
    for obj in iter_existing_tasks(lang):
        # 1) Fingerprint collision means the task already exists.
        if obj.get("fp") == fp:
            return None

        # 2) Track the largest numeric task_id suffix for this language.
        tid = obj.get("task_id")
        if isinstance(tid, str):
            m = re.search(r"/(\d+)$", tid)
            if m:
                num = int(m.group(1))
                if num > max_num:
                    max_num = num

    return max_num + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lang",
        required=True,
        choices=[
            "Python",
            "Fortran",
            "COBOL",
            "Ada",
            "Octave",
            "Prolog",
            "Julia",
            "Lua",
            "Lisp",
            "OCaml",
            "D",
            "Tcl",
            "REXX",
        ],
    )
    ap.add_argument("--difficulty", required=True, choices=["easy", "medium", "hard"])
    ap.add_argument("--instruction", required=True)
    ap.add_argument("--solution")
    ap.add_argument("--solution-file")
    ap.add_argument("--tests-json")
    ap.add_argument("--tests-file")
    ap.add_argument("--topic")
    ap.add_argument("--tags")
    args = ap.parse_args()

    fp_out = INCOMING / f"{args.lang}.jsonl"
    sol = args.solution or pathlib.Path(args.solution_file).read_text(encoding="utf-8")
    tests_txt = args.tests_json or pathlib.Path(args.tests_file).read_text(encoding="utf-8")
    tests = json.loads(tests_txt)
    assert isinstance(tests, list) and all("input" in t and "output" in t for t in tests)

    code = sanitize_code(sol)
    fp = task_fingerprint(args.lang, args.instruction)
    k = next_id(args.lang, fp)
    if k is None:
        print(f"SKIP duplicate (fp={fp})", file=sys.stderr)
        sys.exit(0)

    item = {
        "task_id": f"{args.lang}/{k:04d}",
        "language": args.lang,
        "difficulty": args.difficulty,
        "instruction": args.instruction,
        "prompt": args.instruction,
        "mode": "io",
        "canonical_solution": code,
        "tests": tests,
        "raw_generation": [],
        "fp": fp,
    }
    if args.topic:
        item["topic"] = args.topic
    if args.tags:
        item["tags"] = [t.strip() for t in args.tags.split(",") if t.strip()]

    with fp_out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Appended {item['task_id']} to {fp_out}")
    append_fp_index(args.lang, fp)


if __name__ == "__main__":
    main()
