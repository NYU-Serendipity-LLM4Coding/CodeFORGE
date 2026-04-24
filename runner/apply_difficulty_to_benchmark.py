# runner/apply_difficulty_to_benchmark.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    import pandas as pd
except ImportError:  # pragma: no cover - runtime dependency
    pd = None  # type: ignore

def require_pandas() -> None:
    if pd is None:
        raise RuntimeError("Missing dependency: pandas. Install with `python -m pip install -r requirements.txt`.")

def load_mapping(csv_path: str) -> pd.DataFrame:
    require_pandas()
    df = pd.read_csv(csv_path, dtype={"lang": str, "task_id": str})
    need = {"lang", "task_id", "difficulty_bucket"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Mapping csv missing columns: {sorted(miss)}")
    return df

def safe_write_jsonl(path: Path, rows: list[dict]):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark-dir", default="benchmark")
    ap.add_argument("--mapping-csv", required=True)
    ap.add_argument("--strict", action="store_true",
                    help="Fail if any benchmark task_id has no bucket in mapping.")
    ap.add_argument("--write-score", action="store_true",
                    help="Also write difficulty_score/solve_rate/solve_count into each task.")
    args = ap.parse_args()

    bench_dir = Path(args.benchmark_dir)
    if not bench_dir.exists():
        raise FileNotFoundError(f"benchmark dir not found: {bench_dir}")

    mapping = load_mapping(args.mapping_csv)

    # build dict lookup
    # keep optional numeric columns if present
    extra_cols = [c for c in ["difficulty_score", "solve_rate", "solve_count"] if c in mapping.columns]
    mp = {}
    for _, r in mapping.iterrows():
        key = (r["lang"], str(r["task_id"]))
        mp[key] = {
            "difficulty": str(r["difficulty_bucket"]),
            **({c: float(r[c]) if c != "solve_count" else int(r[c]) for c in extra_cols} if extra_cols else {}),
        }

    touched_total = 0
    missing_total = 0

    for jsonl in sorted(bench_dir.glob("*.jsonl")):
        lang = jsonl.stem
        rows = []
        touched = 0
        missing = 0

        for line in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            tid = str(obj.get("task_id"))

            key = (lang, tid)
            if key not in mp:
                missing += 1
                if args.strict:
                    raise KeyError(f"Missing bucket for ({lang}, {tid}) in {args.mapping_csv}")
                # non-strict: leave as-is
                rows.append(obj)
                continue

            obj["difficulty"] = mp[key]["difficulty"]
            if args.write_score:
                for c in extra_cols:
                    obj[c] = mp[key][c]
            rows.append(obj)
            touched += 1

        safe_write_jsonl(jsonl, rows)
        touched_total += touched
        missing_total += missing
        print(f"[apply] {lang}: wrote difficulty for {touched} tasks, missing={missing}")

    print(f"[apply] Done. updated={touched_total}, missing_total={missing_total}")

if __name__ == "__main__":
    main()
