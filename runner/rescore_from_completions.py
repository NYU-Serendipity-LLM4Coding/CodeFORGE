#!/usr/bin/env python3
"""Rescore saved completions against the current evaluator.

Use this when you change the evaluation environment (e.g., COBOL compile flags)
and want to recompute pass/fail WITHOUT re-calling any model.

Reads:
  - completions JSONL produced by eval_passk_detailed (`--save-completions`)
  - benchmark/<LANG>.jsonl for tests

Writes (under meta/runs by default):
  - attempts_<out_run_id>.csv
  - attempts_<out_run_id>.jsonl

Example:
  python3 rescore_from_completions.py \
    --lang COBOL \
    --completions meta/runs/completions_COBOL_1768301117.jsonl \
    --models anthropic/claude-sonnet-4.5 google/gemini-3-pro-preview \
    --max-workers 4

Notes:
  - This script does NOT require any API key.
  - It uses your current `scripts/utils.py::eval_code_on_tests` and `sanitize_code`.
"""

import argparse
import concurrent.futures
import csv
import inspect
import json
import os
import pathlib
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

# Wire up scripts/ on the import path and pull in shared helpers.
HERE = pathlib.Path(__file__).resolve()
PROJECT_ROOT = HERE.parent if (HERE.parent / "scripts").is_dir() else HERE.parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import eval_code_on_tests, sanitize_code, ROOT  # type: ignore


@dataclass
class AttemptResult:
    run_id: str
    lang: str
    model: str
    task_id: str
    attempt_idx: int
    seed: int
    passed: bool
    status: str
    error_summary: str
    latency_s: float

    # Keep schema close to eval_passk_detailed outputs
    finish_reason: Optional[str] = None
    completion_tokens: Optional[int] = None


def load_tasks(lang: str) -> Dict[str, Dict[str, Any]]:
    bench_path = ROOT / "benchmark" / f"{lang}.jsonl"
    if not bench_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {bench_path}")
    tasks: Dict[str, Dict[str, Any]] = {}
    with bench_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            tid = str(t.get("task_id", ""))
            if not tid:
                continue
            tasks[tid] = t
    return tasks


def dynamic_sanitize(code_raw: str, lang: str) -> str:
    sig = inspect.signature(sanitize_code)
    params = list(sig.parameters.values())
    if len(params) == 1:
        return sanitize_code(code_raw)  # type: ignore[arg-type]
    return sanitize_code(code_raw, lang)  # type: ignore[arg-type]


def dynamic_eval(task: Dict[str, Any], code: str, lang: str, timeout: float) -> Any:
    tests = task.get("tests", [])
    if not isinstance(tests, list):
        raise ValueError(f"task['tests'] is not a list for task_id={task.get('task_id')}")
    return eval_code_on_tests(lang=lang, code=code, tests=tests, timeout=timeout)


def interpret_eval_result(result: Any) -> Tuple[bool, str, str]:
    passed = False
    status = "UNKNOWN"
    error_summary = ""

    if isinstance(result, dict):
        ok = bool(result.get("ok", False))
        base_status = str(result.get("status", "")).upper()

        if ok and base_status == "OK":
            return True, "OK", ""

        if base_status == "COMPILE_ERROR":
            stderr = result.get("stderr", "")
            if not isinstance(stderr, str):
                stderr = str(stderr)
            return False, "COMPILE_ERROR", stderr.replace("\n", " ")[:400]

        if base_status == "FAIL":
            last = result.get("last") or {}
            rc = last.get("rc")
            out = last.get("out", "")
            err = last.get("err", "")
            if not isinstance(out, str):
                out = str(out)
            if not isinstance(err, str):
                err = str(err)
            err_upper = err.upper()

            if rc == -999 or "TIMEOUT" in err_upper:
                return False, "TIMEOUT", f"TIMEOUT rc={rc} err={err[:200]}".replace("\n", " ")[:400]
            if rc not in (0, None):
                return False, "RUNTIME_ERROR", f"RUNTIME_ERROR rc={rc} err={err[:200]}".replace("\n", " ")[:400]
            return False, "WRONG_ANSWER", (
                "WRONG_ANSWER: program ran but output did not match expected; "
                f"last_out={out[:200]!r}"
            ).replace("\n", " ")[:400]

        passed = ok
        status = base_status or ("OK" if ok else "FAILED")
        return passed, status, error_summary

    try:
        passed = bool(result)
    except Exception:
        passed = False
    return passed, "OK" if passed else "FAILED", ""


def _rescore_one(
    out_run_id: str,
    task_map: Dict[str, Dict[str, Any]],
    rec: Dict[str, Any],
    timeout_s: float,
) -> AttemptResult:
    lang = str(rec.get("lang", ""))
    model = str(rec.get("model", ""))
    task_id = str(rec.get("task_id", ""))
    attempt_idx = int(rec.get("attempt_idx", 0))
    seed = int(rec.get("seed", 0))
    raw = rec.get("raw_completion", "")
    if raw is None:
        raw = ""
    raw = str(raw)

    t0 = time.time()

    if task_id not in task_map:
        latency = time.time() - t0
        return AttemptResult(
            run_id=out_run_id,
            lang=lang,
            model=model,
            task_id=task_id,
            attempt_idx=attempt_idx,
            seed=seed,
            passed=False,
            status="MISSING_TASK",
            error_summary="Task id not found in benchmark file",
            latency_s=latency,
        )

    if raw.strip().startswith("__API_ERROR__") or raw.strip() == "":
        latency = time.time() - t0
        return AttemptResult(
            run_id=out_run_id,
            lang=lang,
            model=model,
            task_id=task_id,
            attempt_idx=attempt_idx,
            seed=seed,
            passed=False,
            status="api_error",
            error_summary=raw[:400],
            latency_s=latency,
        )

    task = task_map[task_id]
    try:
        code = dynamic_sanitize(raw, lang)
        eval_result = dynamic_eval(task, code, lang, timeout_s)
        passed, status, error_summary = interpret_eval_result(eval_result)
    except Exception as e:
        passed = False
        status = "eval_error"
        error_summary = f"{type(e).__name__}: {e}"[:400]

    latency = time.time() - t0
    return AttemptResult(
        run_id=out_run_id,
        lang=lang,
        model=model,
        task_id=task_id,
        attempt_idx=attempt_idx,
        seed=seed,
        passed=passed,
        status=status,
        error_summary=error_summary,
        latency_s=latency,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="Benchmark language (e.g., COBOL)")
    ap.add_argument("--completions", required=True, help="Path to completions_*.jsonl")
    ap.add_argument("--models", nargs="*", default=None, help="Optional model filter (space-separated)")
    ap.add_argument("--out-run-id", default=None, help="Output run id (default: <lang>_rescore_<ts>)")
    ap.add_argument("--timeout", type=float, default=10.0, help="Timeout per eval")
    ap.add_argument("--max-workers", type=int, default=4, help="Parallel workers for rescoring")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: meta/runs)")
    args = ap.parse_args()

    lang = args.lang
    out_run_id = args.out_run_id or f"{lang}_rescore_{int(time.time())}"

    task_map = load_tasks(lang)

    # Load completion records
    records: List[Dict[str, Any]] = []
    with open(args.completions, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # Ensure lang in record
            rec.setdefault("lang", lang)
            if args.models and rec.get("model") not in set(args.models):
                continue
            records.append(rec)

    results: List[AttemptResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as ex:
        futs = [
            ex.submit(_rescore_one, out_run_id, task_map, rec, float(args.timeout))
            for rec in records
        ]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            results.append(fut.result())
            if i % 100 == 0:
                print(f"[rescore] {i}/{len(records)} done...", flush=True)

    results.sort(key=lambda r: (r.model, r.task_id, r.attempt_idx))

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else (ROOT / "meta" / "runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"attempts_{out_run_id}.csv"
    jsonl_path = out_dir / f"attempts_{out_run_id}.jsonl"

    fieldnames = [
        "run_id",
        "lang",
        "model",
        "task_id",
        "attempt_idx",
        "seed",
        "passed",
        "status",
        "error_summary",
        "latency_s",
        "finish_reason",
        "completion_tokens",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f_csv:
        w = csv.DictWriter(f_csv, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row = asdict(r)
            row["passed"] = int(bool(row["passed"]))
            w.writerow(row)

    with jsonl_path.open("w", encoding="utf-8") as f_jsonl:
        for r in results:
            f_jsonl.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    print(f"[rescore] Saved {len(results)} attempts to:")
    print(f"  - {csv_path}")
    print(f"  - {jsonl_path}")


if __name__ == "__main__":
    main()
