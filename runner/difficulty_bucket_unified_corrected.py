# runner/difficulty_bucket_unified_corrected.py
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pandas as pd
except ImportError:  # pragma: no cover - runtime dependency
    pd = None  # type: ignore

def require_pandas() -> None:
    if pd is None:
        raise RuntimeError("Missing dependency: pandas. Install with `python -m pip install -r requirements.txt`.")

DEFAULT_MODELS = [
    "anthropic/claude-sonnet-4.5",
    "google/gemini-3-pro-preview",
    "openai/gpt-5.1-codex-max",
    "deepseek/deepseek-v3.2-speciale",
    "x-ai/grok-4",
    "z-ai/glm-4.6v",
    "qwen/qwen3-max",
]

BUCKET_LABELS_3 = ["easy", "medium", "hard"]

def load_attempts(glob_pat: str) -> pd.DataFrame:
    require_pandas()
    paths = sorted(Path().glob(glob_pat))
    if not paths:
        raise FileNotFoundError(f"No files match: {glob_pat}")

    dfs = [pd.read_csv(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True)

    need = {"lang", "model", "task_id", "attempt_idx", "passed"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Missing columns in attempts csv: {sorted(miss)}")

    df["lang"] = df["lang"].astype(str)
    df["model"] = df["model"].astype(str)
    df["task_id"] = df["task_id"].astype(str)
    df["attempt_idx"] = pd.to_numeric(df["attempt_idx"], errors="coerce").fillna(0).astype(int)
    df["passed"] = pd.to_numeric(df["passed"], errors="coerce").fillna(0).astype(int)
    return df

def compute_passk(df: pd.DataFrame, k: int, models: list[str]) -> pd.DataFrame:
    df = df[df["model"].isin(models)].copy()

    # Auto-detect attempt_idx convention:
    # - if logs are 0..k-1 (your eval_passk_detailed outputs this), keep [0, k-1]
    # - if logs are 1..k, keep [1, k]
    min_idx = int(df["attempt_idx"].min()) if len(df) else 0
    if min_idx == 0:
        lo, hi = 0, k - 1
    else:
        lo, hi = 1, k

    df = df[df["attempt_idx"].between(lo, hi)].copy()

    # pass_k = max(passed) among the first k attempts in the kept window
    g = (
        df.groupby(["lang", "model", "task_id"], as_index=False)
          .agg(
              pass_k=("passed", "max"),
              n_attempts_observed=("attempt_idx", "nunique"),
          )
    )
    return g

def assign_terciles_per_lang(df_task: pd.DataFrame) -> pd.DataFrame:
    out = []
    for lang, g in df_task.groupby("lang", sort=True):
        g = g.copy()

        # sort for reproducibility, and for stable tie-breaking
        g = g.sort_values(["difficulty_score", "task_id"], ascending=[True, True], kind="mergesort")

        if len(g) < 3:
            g["difficulty_bucket"] = "medium"
            out.append(g)
            continue

        # rank(method="first") => unique ranks even under heavy ties
        r = g["difficulty_score"].rank(method="first")
        g["difficulty_bucket"] = pd.qcut(r, q=3, labels=BUCKET_LABELS_3)

        out.append(g)

    return pd.concat(out, ignore_index=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts-glob", default="meta/runs/attempts_*.csv")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="meta/difficulty/buckets_k5_unified.csv")
    ap.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Reference model set R. Default: the 7 models used in the paper.",
    )
    ap.add_argument(
        "--require-all-models",
        action="store_true",
        help="Only bucket tasks that have results for ALL reference models. (Recommended)",
    )
    args = ap.parse_args()

    models = args.models if args.models else DEFAULT_MODELS

    df = load_attempts(args.attempts_glob)
    passk = compute_passk(df, k=args.k, models=models)

    # pivot to task × model matrix
    M = passk.pivot_table(
        index=["lang", "task_id"],
        columns="model",
        values="pass_k",
        aggfunc="max",
    )

    # ensure all model columns exist
    for m in models:
        if m not in M.columns:
            M[m] = pd.NA
    M = M[models]

    n_models_observed = M.notna().sum(axis=1).astype(int)

    if args.require_all_models:
        keep = (n_models_observed == len(models))
        dropped = int((~keep).sum())
        if dropped > 0:
            print(f"[bucket] Dropping {dropped} tasks without full model coverage ({len(models)} models required).")
        M = M[keep]
        n_models_observed = n_models_observed[keep]

    # solve_count: number of models that solve the task
    solve_count = M.fillna(0).sum(axis=1).astype(int)

    denom = len(models) if args.require_all_models else n_models_observed.replace(0, pd.NA)
    solve_rate = (solve_count / denom).astype(float)

    D = (
        solve_rate.rename("solve_rate")
        .to_frame()
        .assign(
            solve_count=solve_count.values,
            n_models_observed=n_models_observed.values,
            difficulty_score=(1.0 - solve_rate).values,
        )
        .reset_index()
    )

    D = assign_terciles_per_lang(D)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    D.to_csv(outp, index=False)

    print(f"[bucket] Wrote: {outp}  (rows={len(D)})")
    summary = (
        D.groupby(["lang", "difficulty_bucket"])
         .size()
         .unstack(fill_value=0)
         .sort_index()
    )
    print("[bucket] Bucket counts per language:")
    print(summary.to_string())

if __name__ == "__main__":
    main()
