# runner/difficulty_bucket_unified_release.py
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

    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)

    need = {"lang", "model", "task_id", "attempt_idx", "passed"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"Missing columns in attempts csv: {sorted(miss)}")

    # normalize types
    df["lang"] = df["lang"].astype(str)
    df["model"] = df["model"].astype(str)
    df["task_id"] = df["task_id"].astype(str)
    df["attempt_idx"] = pd.to_numeric(df["attempt_idx"], errors="coerce").fillna(0).astype(int)
    df["passed"] = pd.to_numeric(df["passed"], errors="coerce").fillna(0).astype(int)

    return df


def compute_passk(df: pd.DataFrame, k: int, models: list[str]) -> pd.DataFrame:
    # keep only reference models
    df = df[df["model"].isin(models)].copy()

    # use only the first k attempts (attempt_idx is 1-based in your logs)
    df = df[df["attempt_idx"].between(1, k)].copy()

    # pass_k = max(passed) among first k attempts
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

        # Historical release behavior:
        # 1) sort by difficulty_score and task_id
        # 2) assign floor(n/3) easy, floor(n/3) medium, and the remainder hard
        #
        # This matches the saved release artifacts under meta/difficulty/.
        g = g.sort_values(["difficulty_score", "task_id"], ascending=[True, True], kind="mergesort")

        if len(g) < 3:
            g["difficulty_bucket"] = "medium"
            out.append(g)
            continue

        n = len(g)
        n_easy = n // 3
        n_medium = n // 3
        n_hard = n - n_easy - n_medium
        g["difficulty_bucket"] = (
            [BUCKET_LABELS_3[0]] * n_easy
            + [BUCKET_LABELS_3[1]] * n_medium
            + [BUCKET_LABELS_3[2]] * n_hard
        )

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

    # ensure all model columns exist (even if missing in the data)
    for m in models:
        if m not in M.columns:
            M[m] = pd.NA
    M = M[models]

    n_models_observed = M.notna().sum(axis=1).astype(int)

    if args.require_all_models:
        keep = (n_models_observed == len(models))
        dropped = int((~keep).sum())
        if dropped > 0:
            print(f"[bucket] Dropping {dropped} tasks without full model coverage "
                  f"({len(models)} models required).")
        M = M[keep]
        n_models_observed = n_models_observed[keep]

    # solve_count: number of models that solve the task (pass_k=1)
    # For safety, treat NA as 0 only after applying require_all_models filter.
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

    # quick summary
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
