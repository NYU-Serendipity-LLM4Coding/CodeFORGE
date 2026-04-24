# runner/analyze_attempts.py
"""
Offline analysis script for llm-coding-bench evaluation runs.

Reads one or more attempts_*.csv files produced by runner/eval_passk_detailed.py,
computes pass@1 / pass@3 / pass@k, error-type distributions, and difficulty/topic breakdowns,
and optionally writes a few simple visualizations.

Typical usage (from project root, outside Docker or inside with extra deps installed):

    python3 runner/analyze_attempts.py \
        --attempts-glob "meta/runs/attempts_*.csv" \
        --k 5

You can also filter by languages / models:

    python3 runner/analyze_attempts.py \
        --attempts-glob "meta/runs/attempts_*.csv" \
        --k 5 \
        --langs Python Ada COBOL \
        --models anthropic/claude-sonnet-4.5

Outputs (in meta/analysis_camera_ready by default):
    - summary_lang_model_k{K}.csv : per (lang, model) pass@1/pass@3/pass@k
    - status_counts.csv           : per (lang, model, status) counts
    - difficulty_stats_k{K}.csv   : per (lang, model, difficulty) pass@1/pass@3/pass@k
    - topic_stats_k{K}.csv        : per (lang, model, topic) pass@1/pass@3/pass@k

    - heatmap_pass1_k{K}.pdf (default; override via --fig-format)
    - errors_by_model.pdf (default; override via --fig-format)
    - difficulty_pass1_by_model_k{K}.pdf (default; override via --fig-format)
"""

import argparse
import glob
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, replace

import sys
import re

# Try to import heavy deps; if missing, we give a clear error later.
try:
    import pandas as pd
except ImportError:  # pragma: no cover - runtime dependency
    pd = None  # type: ignore

try:
    import matplotlib.pyplot as plt
    import matplotlib
except ImportError:  # pragma: no cover
    plt = None  # type: ignore
    matplotlib = None  # type: ignore

try:
    import seaborn as sns
except ImportError:  # pragma: no cover
    sns = None  # type: ignore


def ensure_deps(want_plots: bool) -> None:
    """Ensure pandas is available (and matplotlib/seaborn if plots are requested)."""
    missing = []
    if pd is None:
        missing.append("pandas")
    if want_plots and (plt is None or sns is None):
        if plt is None:
            missing.append("matplotlib")
        if sns is None:
            missing.append("seaborn")

    if missing:
        raise RuntimeError(
            "Missing analysis dependencies: "
            + ", ".join(missing)
            + ". Please install them, e.g. `pip install pandas matplotlib seaborn`."
        )



# -----------------------------
# Plotting helpers (iJCNN/IEEE-friendly)
# -----------------------------

@dataclass(frozen=True)
class PlotConfig:
    # Output format: prefer vector PDF for papers
    fig_format: str = "pdf"  # pdf|png|svg
    fig_dpi: int = 300       # used only for raster outputs like png
    fig_width: str = "column"  # column|text (IEEE two-column widths)
    style: str = "paper"       # paper|default
    include_titles: bool = False
    heatmap_annot: Optional[bool] = None  # None => auto
    heatmap_width_scale: float = 1.0  # multiply heatmap width to make cells wider
    heatmap_height_scale: float = 1.0  # multiply heatmap height to make cells shorter/taller
    heatmap_cbar_orientation: str = "vertical"  # vertical|horizontal (horizontal can free width)
    heatmap_cbar_pad: float = 0.10  # pad between heatmap and colorbar (used for horizontal cbar)

    # Labeling
    label_mode: str = "short"  # short|full
    max_model_label_len: int = 18
    model_alias: tuple[str, ...] = ()  # repeated "full=short"

    # Topic labeling (used in model×topic heatmaps)
    topic_label_mode: str = "pretty"  # raw|pretty|short
    topic_alias: tuple[str, ...] = ()  # repeated "raw=display"

    # Colors / sizing
    font_size: int = 8
    cmap: str = "viridis"          # heatmap colormap
    palette: str = "okabe"         # discrete palette for bars/lines

    # Bar charts
    bar_orientation: str = "auto"  # auto|horizontal|vertical
    bar_colors: Optional[str] = None  # indices like "2,3,4" or hex list "#..,#.."
    # Multiply computed bar-figure height (smaller => shorter / more compressed)
    bar_height_scale: float = 1.0
    bar_height_min: float = 2.2   # min figure height for horizontal bar plots

    # Spacing & label placement
    bar_thickness: float = 0.92  # 1.0 => (almost) no gaps between bars
    xlabel_pad: float = 0.0      # smaller/negative => closer to axis
    legend_y: float = -0.28      # legend y anchor (errors_by_model, horizontal)
    # Difficulty plot (grouped bars)
    difficulty_legend_y: float = -0.18  # legend y anchor for difficulty plot (bbox_to_anchor y)
    difficulty_height_min: float = 2.2  # min figure height (inches) for difficulty plot
    difficulty_bottom: float = -1.0     # if >0, apply fig.subplots_adjust(bottom=...)

def fig_width_inches(fig_width: str) -> float:
    # IEEE/IEEEtran typical sizing: one column ~88mm (3.45in), two columns ~182mm (7.16in)
    widths = {"column": 3.45, "text": 7.16}
    return widths.get(fig_width, widths["column"])


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))



# ---- Labels & palettes ----

# You can extend/override these via CLI: --model-alias "full=short" (repeatable)
_DEFAULT_MODEL_ALIASES = {
    "anthropic/claude-sonnet-4.5": "Claude-4.5",
    "deepseek/deepseek-v3.2-speciale": "DeepSeek-V3.2",
    "google/gemini-3-pro-preview": "Gemini-3 Pro",
    "openai/gpt-5.1-codex-max": "GPT-5.1 Codex",
    "qwen/qwen3-max": "Qwen3 Max",
    "x-ai/grok-4": "Grok-4",
    "z-ai/glm-4.6v": "GLM-4.6V",
}

# Topic aliases for plotting (display only). Raw topic keys remain unchanged in CSV outputs.
_DEFAULT_TOPIC_ALIASES = {
    "math_number_theory": "number theory",
    "misc_io": "misc",
}

_STATUS_ALIASES = {
    "OK": "OK",
    "WRONG_ANSWER": "Wrong",
    "COMPILE_ERROR": "Compile",
    "RUNTIME_ERROR": "Runtime",
    "TIMEOUT": "Timeout",
    "api_error": "API",
}

# Okabe–Ito palette (color-blind friendly, common in academic figures)
OKABE_ITO = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]


def _parse_kv_pairs(pairs: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs or ():
        if not p or "=" not in p:
            continue
        k, v = p.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k and v:
            out[k] = v
    return out


def build_model_alias_map(extra: tuple[str, ...]) -> dict[str, str]:
    m = dict(_DEFAULT_MODEL_ALIASES)
    m.update(_parse_kv_pairs(extra))
    return m


def build_topic_alias_map(extra: tuple[str, ...]) -> dict[str, str]:
    m = dict(_DEFAULT_TOPIC_ALIASES)
    m.update(_parse_kv_pairs(extra))
    return m

def format_topic_label(topic: str, cfg: PlotConfig, alias_map: dict[str, str]) -> str:
    """Format topic labels for plots only.

    raw: keep as-is
    pretty: underscores→spaces; apply alias_map if present
    short: apply aliases + light abbreviations
    """
    if topic is None:
        return ""
    raw = str(topic)
    mode = (cfg.topic_label_mode or "pretty").lower()
    # Apply explicit alias on raw key when available
    disp = alias_map.get(raw, raw)
    if mode in {"pretty", "short"}:
        disp = disp.replace("_", " ")
    if mode == "short":
        if len(disp) > 14:
            disp = disp.replace("number theory", "nt")
            disp = disp.replace("theory", "th")
            disp = disp.replace("evaluation", "eval")
            disp = disp.replace("parsing", "parse")
    return disp




def shorten_model_label(model: str, cfg: PlotConfig, alias_map: dict[str, str]) -> str:
    if cfg.label_mode == "full":
        return model

    if model in alias_map:
        s = alias_map[model]
    else:
        s = model.split("/")[-1]

    s = s.replace("_", "-")

    # Light heuristics for common names (keeps this readable without being too clever).
    for a, b in [
        ("gpt", "GPT"),
        ("claude", "Claude"),
        ("gemini", "Gemini"),
        ("deepseek", "DeepSeek"),
        ("qwen", "Qwen"),
        ("grok", "Grok"),
        ("glm", "GLM"),
    ]:
        s = re.sub(rf"\b{a}\b", b, s, flags=re.IGNORECASE)

    # Trim very long labels with a middle ellipsis (keeps suffix/version visible).
    max_len = max(8, int(cfg.max_model_label_len))
    if len(s) > max_len:
        head = max_len - 6
        s = f"{s[:head]}…{s[-5:]}"
    return s


def make_unique_labels(labels: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for x in labels:
        k = x
        if k not in seen:
            seen[k] = 1
            out.append(k)
        else:
            seen[k] += 1
            out.append(f"{k}#{seen[k]}")
    return out


def resolve_palette(name: str) -> list[str]:
    n = (name or "").strip().lower()
    # Allow custom comma-separated hex colors: "#112233,#445566,..."
    if "," in n and "#" in n:
        parts = [p.strip() for p in name.split(",")]
        hexes = [p for p in parts if p.startswith("#") and len(p) in {4, 7}]
        if len(hexes) >= 2:
            return hexes
    if n in {"okabe", "okabe-ito", "okabe_ito"}:
        return OKABE_ITO

    # Try seaborn palettes if available
    if sns is not None:
        try:
            return list(sns.color_palette(n).as_hex())
        except Exception:
            pass

    # Fall back to matplotlib colormaps (tab10 etc.)
    try:
        cmap = plt.get_cmap(n)
        if hasattr(cmap, "colors"):
            import matplotlib.colors as mcolors
            return [mcolors.to_hex(c) for c in cmap.colors]
    except Exception:
        pass

    # Final fallback
    try:
        import matplotlib.colors as mcolors
        return [mcolors.to_hex(c) for c in plt.get_cmap("tab10").colors]
    except Exception:
        return OKABE_ITO


def _parse_color_indices(spec: str, palette_len: int) -> list[int]:
    raw = [x.strip() for x in (spec or "").split(",") if x.strip()]
    if not raw:
        return []
    idx = []
    for x in raw:
        try:
            idx.append(int(x))
        except Exception:
            return []
    # If user gives 1-based indices (common), convert to 0-based.
    if 0 not in idx and all(i >= 1 for i in idx) and max(idx) <= palette_len:
        idx = [i - 1 for i in idx]
    return [i % palette_len for i in idx]


def pick_bar_colors(cfg: PlotConfig, n: int) -> list[str]:
    colors = resolve_palette(cfg.palette)
    # Prefer to avoid pure black fill unless explicitly requested.
    non_black = [c for c in colors if c.lower() != "#000000"]
    base = non_black if len(non_black) >= 2 else colors

    if cfg.bar_colors:
        # If user passes hex list, use that.
        if "#" in cfg.bar_colors and "," in cfg.bar_colors:
            user_cols = resolve_palette(cfg.bar_colors)
            base = user_cols
        else:
            idx = _parse_color_indices(cfg.bar_colors, len(colors))
            if idx:
                base = [colors[i] for i in idx]

    if not base:
        base = OKABE_ITO

    out = [base[i % len(base)] for i in range(n)]
    return out



def apply_plot_style(style: str, font_size: int = 8, palette: str = "okabe") -> None:
    """Apply a reproducible matplotlib style suitable for IEEE/iJCNN papers.

    Important: seaborn.set_theme can overwrite rcParams. If seaborn is used,
    apply seaborn first and then override rcParams so fonts/sizes/colors stick.
    """
    if plt is None or matplotlib is None:
        return

    # Apply seaborn base theme first (if present)
    if sns is not None:
        try:
            if style == "paper":
                sns.set_theme(context="paper", style="ticks")
            else:
                sns.set_theme()
        except Exception:
            pass

    base = max(4, int(font_size))
    tick = max(4, base - 1)
    legend = max(4, base - 1)

    # Set rcParams after seaborn so they persist
    if style == "paper":
        matplotlib.rcParams.update({
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "dejavuserif",

            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": base,
            "xtick.labelsize": tick,
            "ytick.labelsize": tick,
            "legend.fontsize": legend,

            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
            "axes.linewidth": 0.8,

            "axes.spines.top": True,
            "axes.spines.right": True,
            "legend.frameon": False,

            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,

            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
    else:
        matplotlib.rcParams.update({
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })

    # Discrete color cycle for lines/bars
    palette_colors = resolve_palette(palette)
    try:
        from cycler import cycler
        matplotlib.rcParams["axes.prop_cycle"] = cycler(color=palette_colors)
    except Exception:
        pass

    if sns is not None:
        try:
            sns.set_palette(palette_colors)
        except Exception:
            pass


def save_figure(out_path: Path, cfg: PlotConfig) -> Path:
    """Save the current matplotlib figure to out_path using cfg.fig_format."""
    # Strip any existing suffix and apply the requested output format.
    base = out_path.with_suffix("")
    final = base.with_suffix(f".{cfg.fig_format.lower()}")
    if cfg.fig_format.lower() in {"png", "jpg", "jpeg", "tif", "tiff"}:
        plt.savefig(final, dpi=cfg.fig_dpi)
    else:
        plt.savefig(final)
    plt.close()
    return final


def _closed_axes_box(ax: "matplotlib.axes.Axes", spine_lw: float = 0.8) -> None:
    """Make axes spines a closed box (top/right visible) for bar charts."""
    # Ensure all spines are visible (paper style disables top/right by default).
    for side in ("left", "bottom", "right", "top"):
        try:
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(spine_lw)
        except Exception:
            pass
    try:
        ax.set_frame_on(True)
    except Exception:
        pass


def _bar_edges(ax: "matplotlib.axes.Axes", lw: float = 0.25, color: str = "#000000") -> None:
    """Add thin edges to bar patches so stacked bars are visually separated."""
    for p in getattr(ax, "patches", []) or []:
        try:
            p.set_edgecolor(color)
            p.set_linewidth(lw)
        except Exception:
            pass



def load_attempts_csvs(pattern: str) -> "pd.DataFrame":
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No CSV files matched pattern {pattern!r}")
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise ValueError('All matched CSV files were empty.')
    df_all = pd.concat(frames, ignore_index=True)

    # Normalize key identifiers to strings for consistent grouping/merging.
    # (In particular, task_id can be parsed as int by pandas if it's all digits,
    # which would break the merge with benchmark/<lang>.jsonl where we read task_id as str.)
    for col in ("run_id", "lang", "model", "task_id"):
        if col in df_all.columns:
            df_all[col] = df_all[col].astype(str)

    # Normalize dtypes
    if "attempt_idx" in df_all.columns:
        df_all["attempt_idx"] = df_all["attempt_idx"].astype(int)
    if "seed" in df_all.columns:
        df_all["seed"] = df_all["seed"].astype(int)
    if "passed" in df_all.columns:
        df_all["passed"] = df_all["passed"].astype(int)
    if "latency_s" in df_all.columns:
        df_all["latency_s"] = df_all["latency_s"].astype(float)

    # Ensure required columns exist
    required = {"run_id", "lang", "model", "task_id", "attempt_idx", "passed", "status"}
    missing = required - set(df_all.columns)
    if missing:
        raise ValueError(f"Missing required columns in attempts CSVs: {missing}")

    return df_all


def compute_task_level_stats(df_attempts: "pd.DataFrame", k: int) -> "pd.DataFrame":
    """
    Collapse per-attempt data to per-task-per-model stats.

    For each (lang, model, task_id) group:
      - sort by attempt_idx ascending
      - pass_1 = 1 if the first attempt passes, else 0
      - pass_3 = 1 if ANY of the first 3 attempts passes, else 0
      - pass_k = 1 if ANY of the first k attempts passes, else 0
      - attempts = total number of attempts available
      - successes = total successes out of all attempts
    """
    def _agg(group: "pd.DataFrame") -> "pd.Series":
        g = group.sort_values("attempt_idx", kind="mergesort")
        first = g.iloc[0]
        pass_1 = int(first["passed"] == 1)

        g3 = g.iloc[: min(3, len(g))]
        pass_3 = int(g3["passed"].max())

        gk = g.iloc[: min(k, len(g))]
        pass_k = int(gk["passed"].max())

        attempts = int(len(g))
        successes = int(g["passed"].sum())
        return pd.Series(
            {
                "pass_1": pass_1,
                "pass_3": pass_3,
                "pass_k": pass_k,
                "attempts": attempts,
                "successes": successes,
            }
        )

    grp_cols = ["lang", "model", "task_id"]
    try:
        task_stats = df_attempts.groupby(grp_cols, as_index=False).apply(_agg, include_groups=False)
    except TypeError:
        # Older pandas: include_groups not supported
        task_stats = df_attempts.groupby(grp_cols, as_index=False).apply(_agg)

    task_stats = task_stats.reset_index(drop=True)
    return task_stats


def summary_by_lang_model(task_stats: "pd.DataFrame", k: int) -> "pd.DataFrame":
    """
    Aggregate per-task stats to per-(lang, model) summary,
    including pass@1 / pass@3 / pass@k.
    """
    agg = (
        task_stats.groupby(["lang", "model"])
        .agg(
            num_tasks=("task_id", "nunique"),
            pass1=("pass_1", "mean"),
            pass3=("pass_3", "mean"),
            passk=("pass_k", "mean"),
            avg_attempts=("attempts", "mean"),
        )
        .reset_index()
    )
    # Convert to percentages for easier reading
    agg["pass1_pct"] = agg["pass1"] * 100.0
    agg["pass3_pct"] = agg["pass3"] * 100.0
    agg["passk_pct"] = agg["passk"] * 100.0
    return agg



def status_counts(df_attempts: "pd.DataFrame") -> "pd.DataFrame":
    """
    Count error / status types per (lang, model, status).
    """
    counts = (
        df_attempts.groupby(["lang", "model", "status"])
        .size()
        .reset_index(name="count")
    )
    return counts





def attach_task_metadata(task_stats: "pd.DataFrame") -> "pd.DataFrame":
    """
    Attach difficulty / topic from benchmark/<lang>.jsonl to task_stats.

    We read each benchmark/<lang>.jsonl once and build a small side table keyed by (lang, task_id).

    Notes:
      - This function is designed to work whether you run from repo root or from runner/.
      - If scripts/utils.py (ROOT) is unavailable, we fall back to the inferred project root.
    """
    here = Path(__file__).resolve()
    project_root = here.parents[1]  # .../llm-coding-bench

    # Prefer ROOT defined in scripts/utils.py (used across this repo), but allow fallback.
    bench_root = None
    try:
        scripts_dir = project_root / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from utils import ROOT  # type: ignore
        bench_root = Path(ROOT)
    except Exception:
        bench_root = project_root

    langs = sorted(task_stats["lang"].unique().tolist())
    meta_rows = []
    for lang in langs:
        bench_path = Path(bench_root) / "benchmark" / f"{lang}.jsonl"
        if not bench_path.is_file():
            continue
        with bench_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    import json
                    obj = json.loads(line)
                except Exception:
                    continue
                task_id = obj.get("task_id")
                if task_id is None:
                    continue
                meta_rows.append(
                    {
                        "lang": str(lang),
                        "task_id": str(task_id),
                        "difficulty": obj.get("difficulty", None),
                        "topic": obj.get("topic", None),
                    }
                )

    if not meta_rows:
        return task_stats

    meta_df = pd.DataFrame(meta_rows)
    merged = task_stats.merge(meta_df, on=["lang", "task_id"], how="left")
    return merged

def plot_difficulty_by_model(
    diff_stats: "pd.DataFrame",
    k: int,
    outdir: Path,
    cfg: PlotConfig,
    value_col: str = "pass1_pct",
    filename: Optional[str] = None,
) -> None:
    """
    Plot pass@{1,3,k} by difficulty bucket for each model (aggregated over languages), as a grouped bar chart.

    This keeps the exact same style knobs as the original pass@1 difficulty plot, but lets you
    choose which metric column to visualize via `value_col`:
      - pass1_pct  => pass@1 (%)
      - pass3_pct  => pass@3 (%)
      - passk_pct  => pass@k (%)
    """
    if diff_stats.empty or value_col not in diff_stats.columns:
        return

    agg = (
        diff_stats.groupby(["model", "difficulty"])
        .agg(metric_pct=(value_col, "mean"))
        .reset_index()
    )

    base_order = ["easy", "medium", "hard"]
    diff_order = [d for d in base_order if d in agg["difficulty"].unique()] + [
        d for d in agg["difficulty"].unique() if d not in base_order
    ]

    alias_map = build_model_alias_map(cfg.model_alias)
    models = sorted(agg["model"].unique())
    model_labels = make_unique_labels([shorten_model_label(m, cfg, alias_map) for m in models])

    piv = (
        agg.pivot(index="model", columns="difficulty", values="metric_pct")
        .reindex(index=models, columns=diff_order)
    )

    width = fig_width_inches(cfg.fig_width)
    n_models = len(models)
    base_h = 2.25 if cfg.fig_width == "column" else 2.65
    height = clamp(
        (base_h + 0.12 * max(0, n_models - 4)) * float(cfg.bar_height_scale),
        float(cfg.difficulty_height_min),
        4.6,
    )

    fig, ax = plt.subplots(figsize=(width, height))

    import numpy as np
    x = np.arange(n_models)

    n_diff = len(diff_order) if len(diff_order) > 0 else 1
    group_width = clamp(0.82 * float(cfg.bar_thickness), 0.25, 0.95)
    bar_width = group_width / max(1, n_diff)

    colors = pick_bar_colors(cfg, n_diff)

    for j, d in enumerate(diff_order):
        offs = (j - (n_diff - 1) / 2.0) * bar_width
        y = piv[d].to_numpy()
        ax.bar(x + offs, y, width=bar_width * 0.95, label=d, color=colors[j])

    ylab = (
        "pass@1 (%)" if value_col == "pass1_pct"
        else ("pass@3 (%)" if value_col == "pass3_pct" else f"pass@{k} (%)")
    )
    ax.set_ylabel(ylab)
    ax.set_xlabel("")
    ax.set_xticks(x)
    ax.set_xticklabels(
        model_labels,
        rotation=25 if n_models > 6 else 0,
        ha="right" if n_models > 6 else "center",
    )

    if cfg.include_titles:
        ax.set_title(f"{ylab} by difficulty (up to k={k} attempts)")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ncol = min(3, max(1, len(labels)))
        ax.legend(
            title=None if cfg.style == "paper" else "difficulty",
            loc="upper center",
            bbox_to_anchor=(0.5, float(cfg.difficulty_legend_y)),
            ncol=ncol,
        )

    _closed_axes_box(ax)
    _bar_edges(ax)

    plt.tight_layout()
    if float(cfg.difficulty_bottom) > 0:
        try:
            fig.subplots_adjust(bottom=float(cfg.difficulty_bottom))
        except Exception:
            pass

    if filename is None:
        tag = "pass1" if value_col == "pass1_pct" else ("pass3" if value_col == "pass3_pct" else "passk")
        filename = f"difficulty_{tag}_by_model_k{k}"

    out_path = outdir / filename
    save_figure(out_path, cfg)

def plot_difficulty_triptych(
    diff_stats: "pd.DataFrame",
    k: int,
    outdir: Path,
    cfg: PlotConfig,
    filename: str = "difficulty_triptych_k5",
) -> None:
    if diff_stats.empty:
        return

    agg = (
        diff_stats.groupby(["model", "difficulty"])
        .agg(
            pass1_pct=("pass1_pct", "mean"),
            pass3_pct=("pass3_pct", "mean"),
            passk_pct=("passk_pct", "mean"),
        )
        .reset_index()
    )

    base_order = ["easy", "medium", "hard"]
    diff_order = [d for d in base_order if d in agg["difficulty"].unique()] + [
        d for d in agg["difficulty"].unique() if d not in base_order
    ]

    alias_map = build_model_alias_map(cfg.model_alias)
    models = sorted(agg["model"].unique())
    model_labels = make_unique_labels([shorten_model_label(m, cfg, alias_map) for m in models])

    import numpy as np
    x = np.arange(len(models))
    n_diff = len(diff_order) if len(diff_order) > 0 else 1
    group_width = clamp(0.82 * float(cfg.bar_thickness), 0.25, 0.95)
    bar_width = group_width / max(1, n_diff)
    colors = pick_bar_colors(cfg, n_diff)

    metrics = [
        ("pass1_pct", "pass@1 (%)"),
        ("pass3_pct", "pass@3 (%)"),
        ("passk_pct", f"pass@{k} (%)"),
    ]

    width = fig_width_inches(cfg.fig_width)

    panel_h = 0.7
    bottom_band = 0.6   # Reserve space for x-ticks and the shared legend.
    total_h = panel_h * 3 + bottom_band

    fig, axes = plt.subplots(
        3, 1,
        figsize=(width, total_h),
        sharex=True,
        gridspec_kw={"hspace": 0.14},
    )

    legend_handles = None
    legend_labels = None

    for i, (ax, (value_col, ylab)) in enumerate(zip(axes, metrics)):
        piv = (
            agg.pivot(index="model", columns="difficulty", values=value_col)
            .reindex(index=models, columns=diff_order)
        )

        for j, d in enumerate(diff_order):
            offs = (j - (n_diff - 1) / 2.0) * bar_width
            y = piv[d].to_numpy()
            bars = ax.bar(x + offs, y, width=bar_width * 0.95, label=d, color=colors[j])

        ax.set_ylabel(ylab)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        _closed_axes_box(ax)
        _bar_edges(ax)

        if i < 2:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
        else:
            ax.set_xticks(x)
            ax.set_xticklabels(
                model_labels,
                rotation=25 if len(models) > 6 else 0,
                ha="right" if len(models) > 6 else "center",
            )
            ax.tick_params(axis="x", pad=1)

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    legend_y = -0.115   # Larger values move the legend closer to the bottom panel.
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="lower center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=min(3, len(legend_labels)),
            frameon=False,
        )
    fig.align_ylabels(axes)
    
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out_path = outdir / filename
    save_figure(out_path, cfg)

def normalize_topic(t: str) -> str:
    """Normalize/merge topic names for analysis.

    We merge:
      - 'arrays extra' / 'arrays_extra' / 'arrays-extra'   -> 'arrays'
      - 'strings extra' / 'strings_extra' / 'strings-extra' -> 'strings'

    This is used for topic-level plots so that we end up with the intended
    10-topic taxonomy (i.e., two '* extra' topics are absorbed).
    """
    if t is None:
        return t  # type: ignore[return-value]
    s = str(t).strip()
    low = s.lower().strip()

    # Normalize separators only for matching (keep original spelling for other topics).
    key = re.sub(r"[_\-]+", " ", low)
    key = re.sub(r"\s+", " ", key).strip()

    if key == "arrays extra":
        return "arrays"
    if key == "strings extra":
        return "strings"
    return s



def difficulty_stats(task_stats_with_meta: "pd.DataFrame") -> "pd.DataFrame":
    """
    Aggregate performance by difficulty bucket (easy/medium/hard) for each model and language.
    """
    if "difficulty" not in task_stats_with_meta.columns:
        return pd.DataFrame()

    df = task_stats_with_meta.dropna(subset=["difficulty"]).copy()
    df["difficulty"] = df["difficulty"].astype(str).str.lower()

    agg = (
        df.groupby(["lang", "model", "difficulty"])
        .agg(
            num_tasks=("task_id", "nunique"),
            pass1=("pass_1", "mean"),
            pass3=("pass_3", "mean"),
            passk=("pass_k", "mean"),
        )
        .reset_index()
    )
    agg["pass1_pct"] = agg["pass1"] * 100.0
    agg["pass3_pct"] = agg["pass3"] * 100.0
    agg["passk_pct"] = agg["passk"] * 100.0
    return agg


def topic_stats(task_stats_with_meta: "pd.DataFrame", min_tasks: int = 5) -> "pd.DataFrame":
    """
    Aggregate performance by topic for each model and language.
    """
    if "topic" not in task_stats_with_meta.columns:
        return pd.DataFrame()

    df = task_stats_with_meta.dropna(subset=["topic"]).copy()
    df["topic"] = df["topic"].astype(str).apply(normalize_topic)

    agg = (
        df.groupby(["lang", "model", "topic"])
        .agg(
            num_tasks=("task_id", "nunique"),
            pass1=("pass_1", "mean"),
            pass3=("pass_3", "mean"),
            passk=("pass_k", "mean"),
        )
        .reset_index()
    )

    if min_tasks > 0:
        agg = agg[agg["num_tasks"] >= min_tasks].reset_index(drop=True)

    agg["pass1_pct"] = agg["pass1"] * 100.0
    agg["pass3_pct"] = agg["pass3"] * 100.0
    agg["passk_pct"] = agg["passk"] * 100.0
    return agg



def topic_stats_model(task_stats_with_meta: "pd.DataFrame", min_tasks: int = 5) -> "pd.DataFrame":
    """
    Aggregate performance by topic for each model, aggregated over languages.

    Note: topic strings are normalized via normalize_topic() (e.g., merging '* extra' topics).
    """
    if "topic" not in task_stats_with_meta.columns:
        return pd.DataFrame()

    df = task_stats_with_meta.dropna(subset=["topic"]).copy()
    df["topic"] = df["topic"].astype(str).apply(normalize_topic)

    agg = (
        df.groupby(["model", "topic"])
        .agg(
            num_tasks=("task_id", "nunique"),
            pass1=("pass_1", "mean"),
            pass3=("pass_3", "mean"),
            passk=("pass_k", "mean"),
        )
        .reset_index()
    )

    if min_tasks > 0:
        agg = agg[agg["num_tasks"] >= min_tasks].reset_index(drop=True)

    agg["pass1_pct"] = agg["pass1"] * 100.0
    agg["pass3_pct"] = agg["pass3"] * 100.0
    agg["passk_pct"] = agg["passk"] * 100.0
    return agg


def plot_heatmap_lang_model(
    summary: "pd.DataFrame",
    value_col: str,
    title: str,
    filename: str,
    outdir: Path,
    cfg: PlotConfig,
) -> None:
    """
    Plot a heatmap for a given metric (e.g., pass1_pct, pass3_pct, passk_pct)
    over (model x language).

    Paper-friendly defaults:
      - fixed figure width (IEEE column/text width)
      - auto-disable cell annotations for large grids
      - vector output by default (PDF)
    """
    if summary.empty or value_col not in summary.columns:
        return

    pivot = summary.pivot(index="model", columns="lang", values=value_col)

    # Keep language labels as-is (topic_label_mode applies only to model×topic heatmaps)
    pivot.columns = make_unique_labels([str(c) for c in pivot.columns])

    # Shorten model labels for paper readability (without changing underlying data)
    alias_map = build_model_alias_map(cfg.model_alias)
    new_index = [shorten_model_label(m, cfg, alias_map) for m in pivot.index]
    pivot.index = make_unique_labels(new_index)

    n_rows, n_cols = pivot.shape
    width = fig_width_inches(cfg.fig_width) * float(cfg.heatmap_width_scale)

    # Height scales gently with row count. Apply optional scaling (to compress/expand cell height).
    max_h = (6.8 if cfg.fig_width == "text" else 5.2) * float(cfg.heatmap_height_scale)
    # Allow a slightly smaller minimum so users can compress tall heatmaps if needed.
    height = clamp((0.28 * n_rows + 1.1) * float(cfg.heatmap_height_scale), 1.2, max_h)

    fig, ax = plt.subplots(figsize=(width, height))
    # Cell annotations: show numeric values inside each heatmap cell.
    # You can disable by setting cfg.heatmap_annot=False.
    annot = True if cfg.heatmap_annot is None else bool(cfg.heatmap_annot)

    sns.heatmap(
        pivot,
        ax=ax,
        annot=annot,
        fmt=".1f",
        annot_kws={"fontsize": 6}, #max(4, int(cfg.font_size) - 2)
        cmap=cfg.cmap,
        cbar_kws=(
            {"shrink": 0.85}
            if (cfg.heatmap_cbar_orientation or "vertical") == "vertical"
            else {"orientation": "horizontal", "shrink": 0.9, "pad": float(cfg.heatmap_cbar_pad)}
        ),
    )

    if cfg.include_titles:
        ax.set_title(title)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelrotation=45)
    ax.tick_params(axis="y", rotation=0)

    # Extra room for rotated x tick labels
    fig.tight_layout()

    out_path = outdir / filename
    save_figure(out_path, cfg)



def _build_topic_heatmap_pivot(
    topic_summary: "pd.DataFrame",
    value_col: str,
    cfg: PlotConfig,
    topic_order: Optional[list[str]] = None,
) -> "pd.DataFrame":
    """Build the display pivot for model×topic heatmaps."""
    pivot = topic_summary.pivot(index="model", columns="topic", values=value_col)

    if topic_order:
        cols = [c for c in topic_order if c in pivot.columns] + [c for c in pivot.columns if c not in set(topic_order)]
        pivot = pivot[cols]
    else:
        counts = (
            topic_summary.groupby("topic")["num_tasks"].sum().sort_values(ascending=False)
            if "num_tasks" in topic_summary.columns else None
        )
        if counts is not None:
            cols = counts.index.tolist() + [c for c in pivot.columns if c not in set(counts.index.tolist())]
            pivot = pivot[cols]
        else:
            pivot = pivot[sorted(pivot.columns, key=lambda x: str(x).lower())]

    topic_alias_map = build_topic_alias_map(cfg.topic_alias)
    pivot.columns = make_unique_labels([format_topic_label(c, cfg, topic_alias_map) for c in pivot.columns])

    alias_map = build_model_alias_map(cfg.model_alias)
    new_index = [shorten_model_label(m, cfg, alias_map) for m in pivot.index]
    pivot.index = make_unique_labels(new_index)
    return pivot


def plot_heatmap_model_topic(
    topic_summary: "pd.DataFrame",
    value_col: str,
    title: str,
    filename: str,
    outdir: Path,
    cfg: PlotConfig,
    topic_order: Optional[list[str]] = None,
) -> None:
    """
    Plot a heatmap over (model x topic) for a given metric column (e.g., pass1_pct/pass3_pct/passk_pct).

    This is styled to match plot_heatmap_lang_model (Fig.3-style), and respects:
      - --heatmap-cbar-orientation (e.g., horizontal colorbar)
      - --font-size / --fig-width / --heatmap-*-scale
      - --label-mode / --model-alias
    """
    if topic_summary.empty or value_col not in topic_summary.columns:
        return

    pivot = _build_topic_heatmap_pivot(topic_summary, value_col=value_col, cfg=cfg, topic_order=topic_order)

    n_rows, n_cols = pivot.shape
    width = fig_width_inches(cfg.fig_width) * float(cfg.heatmap_width_scale)

    max_h = (6.8 if cfg.fig_width == "text" else 5.2) * float(cfg.heatmap_height_scale)
    height = clamp((0.28 * n_rows + 1.1) * float(cfg.heatmap_height_scale), 1.2, max_h)

    fig, ax = plt.subplots(figsize=(width, height))

    annot = True if cfg.heatmap_annot is None else bool(cfg.heatmap_annot)
    sns.heatmap(
        pivot,
        ax=ax,
        annot=annot,
        fmt=".1f",
        annot_kws={"fontsize": 6}, #max(4, int(cfg.font_size) - 2)
        cmap=cfg.cmap,
        cbar_kws=(
            {"shrink": 0.85}
            if (cfg.heatmap_cbar_orientation or "vertical") == "vertical"
            else {"orientation": "horizontal", "shrink": 0.9, "pad": float(cfg.heatmap_cbar_pad)}
        ),
    )

    if cfg.include_titles:
        ax.set_title(title)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelrotation=45, pad=-1)
    ax.tick_params(axis="y", rotation=0, pad=1)

    fig.tight_layout()
    out_path = outdir / filename
    save_figure(out_path, cfg)


def plot_topic_heatmap_triptych(
    topic_summary: "pd.DataFrame",
    k: int,
    outdir: Path,
    cfg: PlotConfig,
    topic_order: Optional[list[str]] = None,
    filename: Optional[str] = None,
) -> None:
    """Plot pass@1 / pass@3 / pass@k topic heatmaps as one triptych.

    Layout choices for the camera-ready figure:
      - a single shared colorbar on the far right
      - y-axis tick labels only on the left-most panel
      - shared normalization across the three panels so the single colorbar is truthful
    """
    needed = ["pass1_pct", "pass3_pct", "passk_pct"]
    if topic_summary.empty or any(c not in topic_summary.columns for c in needed):
        return

    pivots = [
        _build_topic_heatmap_pivot(topic_summary, value_col="pass1_pct", cfg=cfg, topic_order=topic_order),
        _build_topic_heatmap_pivot(topic_summary, value_col="pass3_pct", cfg=cfg, topic_order=topic_order),
        _build_topic_heatmap_pivot(topic_summary, value_col="passk_pct", cfg=cfg, topic_order=topic_order),
    ]

    import numpy as np

    # Shared normalization is required for a single shared colorbar.
    finite_vals = np.concatenate([
        p.to_numpy(dtype=float, copy=True).ravel() for p in pivots if p.size > 0
    ])
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    if finite_vals.size == 0:
        return
    vmin = float(np.min(finite_vals))
    vmax = float(np.max(finite_vals))
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1.0

    n_rows, _ = pivots[0].shape
    width = fig_width_inches("text") * 1.4
    max_h = (6.8 if cfg.fig_width == "text" else 5.2) * float(cfg.heatmap_height_scale)
    height = clamp((0.28 * n_rows + 1.1) * float(cfg.heatmap_height_scale)*0.7, 1.6, max_h)

    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045], wspace=0.06)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    annot = True if cfg.heatmap_annot is None else bool(cfg.heatmap_annot)
    titles = [None, None, None]

    for i, (ax, pivot, panel_title) in enumerate(zip(axes, pivots, titles)):
        sns.heatmap(
            pivot,
            ax=ax,
            annot=annot,
            fmt=".1f",
            annot_kws={"fontsize": 6},
            cmap=cfg.cmap,
            vmin=vmin,
            vmax=vmax,
            cbar=(i == 2),
            cbar_ax=cax if i == 2 else None,
            cbar_kws={"orientation": "vertical"},
        )

        if cfg.include_titles and panel_title:
            ax.set_title(panel_title)

        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=45, labelrotation=45, pad=-1)

        if i == 0:
            ax.tick_params(axis="y", rotation=0, pad=1, left=True, labelleft=True)
        else:
            ax.tick_params(axis="y", rotation=0, left=False, labelleft=False)

    try:
        cax.tick_params(labelsize=max(4, int(cfg.font_size) - 1))
    except Exception:
        pass

    if filename is None:
        filename = f"topic_heatmap_triptych_k{k}"

    fig.tight_layout()
    out_path = outdir / filename
    save_figure(out_path, cfg)


def plot_errors_by_model(df_attempts: "pd.DataFrame", outdir: Path, cfg: PlotConfig) -> None:
    """
    Plot a stacked bar chart of error / status distribution per model (aggregated over languages).

    New controls:
      - --bar-orientation {auto,horizontal,vertical}
      - --bar-colors to select specific palette colors for bars
      - --label-mode/--model-alias to shorten model names
    """
    counts = (
        df_attempts.groupby(["model", "status"])
        .size()
        .reset_index(name="count")
    )

    # Exclude system-level failures (not model mistakes)
    counts = counts[~counts["status"].isin(["TIMEOUT", "api_error"])].copy()
    if counts.empty:
        return

    total_per_model = counts.groupby("model")["count"].transform("sum")
    counts["pct"] = 100.0 * counts["count"] / total_per_model

    pivot = counts.pivot(index="model", columns="status", values="pct").fillna(0.0)

    status_order = ["OK", "WRONG_ANSWER", "COMPILE_ERROR", "RUNTIME_ERROR"]
    status_order = [s for s in status_order if s in pivot.columns] + [
        c for c in pivot.columns if c not in status_order
    ]
    pivot = pivot[status_order]

    # Short labels (models + statuses) for readability in a single column
    alias_map = build_model_alias_map(cfg.model_alias)
    model_labels = [shorten_model_label(m, cfg, alias_map) for m in pivot.index]
    pivot.index = make_unique_labels(model_labels)

    pivot.columns = [_STATUS_ALIASES.get(s, s) for s in pivot.columns]

    # Orientation selection
    orient = (cfg.bar_orientation or "auto").lower()
    if orient == "auto":
        orient = "horizontal" if (cfg.fig_width == "column" or len(pivot.index) > 6) else "vertical"

    width = fig_width_inches(cfg.fig_width)
    n_models = len(pivot.index)
    n_status = len(pivot.columns)

    if orient == "horizontal":
        height = clamp((1.2 + 0.22 * n_models) * float(cfg.bar_height_scale), float(cfg.bar_height_min), 6.8)
        colors = pick_bar_colors(cfg, n_status)
        ax = pivot.plot(kind="barh", stacked=True, figsize=(width, height), color=colors, width=float(cfg.bar_thickness))
        ax.set_xlabel("Attempts (%)", labelpad=float(cfg.xlabel_pad))
        ax.set_ylabel("")
        # Legend below
        ncol = max(1, n_status)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, float(cfg.legend_y)), ncol=ncol)
    else:
        height = 2.6 if cfg.fig_width == "column" else 3.0
        height = clamp((height + 0.08 * max(0, n_status - 6)) * float(cfg.bar_height_scale), 2.4, 4.0)
        colors = pick_bar_colors(cfg, n_status)
        ax = pivot.plot(kind="bar", stacked=True, figsize=(width, height), color=colors, width=float(cfg.bar_thickness))
        ax.set_ylabel("Attempts (%)")
        ax.set_xlabel("")
        if n_models > 6:
            ax.tick_params(axis="x", rotation=25)
        else:
            ax.tick_params(axis="x", rotation=0)
        ncol = max(1, n_status)
        ax.legend(
            title=None if cfg.style == "paper" else "status",
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=ncol,
        )

    if cfg.include_titles:
        ax.set_title("Error / status distribution per model")

    # "Closed" frame + thin edges between stacked bar segments.
    _closed_axes_box(ax)
    _bar_edges(ax)

    plt.tight_layout()
    out_path = outdir / "errors_by_model"
    save_figure(out_path, cfg)

CAMERA_READY_K = 5


def build_camera_ready_plot_configs() -> dict[str, PlotConfig]:
    """Hard-coded figure configs for reproducing the camera-ready plots.

    These values consolidate the final style knobs the user kept from earlier
    iJCNN and camera-ready analysis drafts.

    The language heatmaps are intentionally kept in code and styled the same
    way as the final topic heatmap so that retained heatmap outputs stay
    visually consistent.
    """
    heatmap_cfg = PlotConfig(
        fig_format="pdf",
        fig_dpi=300,
        fig_width="column",
        style="paper",
        include_titles=False,
        heatmap_annot=None,
        heatmap_width_scale=1.0,
        heatmap_height_scale=0.9,
        heatmap_cbar_orientation="horizontal",
        heatmap_cbar_pad=0.19,
        label_mode="short",
        max_model_label_len=18,
        model_alias=(),
        topic_label_mode="pretty",
        topic_alias=(),
        font_size=7,
        cmap="viridis",
        palette="okabe",
        bar_orientation="auto",
        bar_colors=None,
        bar_height_scale=1.0,
        bar_height_min=2.2,
        bar_thickness=0.92,
        xlabel_pad=0.0,
        legend_y=-0.28,
        difficulty_legend_y=-0.18,
        difficulty_height_min=2.2,
        difficulty_bottom=-1.0,
    )

    difficulty_cfg = PlotConfig(
        fig_format="pdf",
        fig_dpi=300,
        fig_width="column",
        style="paper",
        include_titles=False,
        heatmap_annot=None,
        heatmap_width_scale=1.0,
        heatmap_height_scale=1.0,
        heatmap_cbar_orientation="vertical",
        heatmap_cbar_pad=0.10,
        label_mode="short",
        max_model_label_len=18,
        model_alias=(),
        topic_label_mode="pretty",
        topic_alias=(),
        font_size=8,
        cmap="viridis",
        palette="okabe",
        bar_orientation="auto",
        bar_colors=None,
        bar_height_scale=0.70,
        bar_height_min=2.2,
        bar_thickness=0.92,
        xlabel_pad=0.0,
        legend_y=-0.28,
        difficulty_legend_y=-0.44,
        difficulty_height_min=1.65,
        difficulty_bottom=0.5,
    )

    error_cfg = PlotConfig(
        fig_format="pdf",
        fig_dpi=300,
        fig_width="column",
        style="paper",
        include_titles=False,
        heatmap_annot=None,
        heatmap_width_scale=1.0,
        heatmap_height_scale=0.9,
        heatmap_cbar_orientation="horizontal",
        heatmap_cbar_pad=0.10,
        label_mode="short",
        max_model_label_len=18,
        model_alias=(),
        topic_label_mode="pretty",
        topic_alias=(),
        font_size=9,
        cmap="viridis",
        palette="Dark2",
        bar_orientation="auto",
        bar_colors="1,2,3,4",
        bar_height_scale=0.7,
        bar_height_min=1.6,
        bar_thickness=1.0,
        xlabel_pad=1.0,
        legend_y=-0.30,
        difficulty_legend_y=-0.18,
        difficulty_height_min=2.2,
        difficulty_bottom=-1.0,
    )

    return {
        "heatmap": heatmap_cfg,
        "topic_heatmap": heatmap_cfg,
        "difficulty": difficulty_cfg,
        "errors": error_cfg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Camera-ready analysis script for llm-coding-bench. "
            "Figure styling is hard-coded to reproduce the paper figures."
        )
    )
    parser.add_argument(
        "--attempts-glob",
        type=str,
        required=True,
        default="meta/runs/attempts_*.csv",
        help="Glob pattern for attempts CSVs (e.g., meta/runs/attempts_*.csv).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="meta/analysis_camera_ready",
        help="Directory to write summary CSVs and plots (default: meta/analysis_camera_ready).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="If set, only write CSV summaries and skip plotting.",
    )
    args = parser.parse_args()

    want_plots = not args.no_plots
    ensure_deps(want_plots=want_plots)

    plot_cfgs = build_camera_ready_plot_configs()
    heatmap_cfg = plot_cfgs["heatmap"]
    difficulty_cfg = plot_cfgs["difficulty"]
    error_cfg = plot_cfgs["errors"]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[analyze_attempts] Loading CSVs matching {args.attempts_glob!r} ...")
    df_attempts = load_attempts_csvs(args.attempts_glob)
    print(f"[analyze_attempts] Loaded {len(df_attempts)} attempt rows.")

    print(f"[analyze_attempts] Computing per-task stats with k={CAMERA_READY_K} ...")
    task_stats = compute_task_level_stats(df_attempts, k=CAMERA_READY_K)

    print("[analyze_attempts] Attaching difficulty/topic metadata from benchmark/<lang>.jsonl (if available) ...")
    task_stats_meta = attach_task_metadata(task_stats)

    print("[analyze_attempts] Aggregating per-(lang, model) summary ...")
    summary_lm = summary_by_lang_model(task_stats_meta, k=CAMERA_READY_K)
    summary_path = outdir / f"summary_lang_model_k{CAMERA_READY_K}.csv"
    summary_lm.to_csv(summary_path, index=False)
    print(f"[analyze_attempts] Wrote {summary_path}")

    print("[analyze_attempts] Computing status / error-type counts ...")
    status_df = status_counts(df_attempts)
    status_path = outdir / "status_counts.csv"
    status_df.to_csv(status_path, index=False)
    print(f"[analyze_attempts] Wrote {status_path}")

    print("[analyze_attempts] Computing difficulty bucket stats ...")
    diff_df = difficulty_stats(task_stats_meta)
    if not diff_df.empty:
        diff_path = outdir / f"difficulty_stats_k{CAMERA_READY_K}.csv"
        diff_df.to_csv(diff_path, index=False)
        print(f"[analyze_attempts] Wrote {diff_path}")
    else:
        print("[analyze_attempts] No difficulty metadata found; skipping difficulty_stats CSV.")

    print("[analyze_attempts] Computing topic-level stats ...")
    topic_df = topic_stats(task_stats_meta, min_tasks=5)
    if not topic_df.empty:
        topic_path = outdir / f"topic_stats_k{CAMERA_READY_K}.csv"
        topic_df.to_csv(topic_path, index=False)
        print(f"[analyze_attempts] Wrote {topic_path}")
    else:
        print("[analyze_attempts] No topic metadata (or too few tasks per topic); skipping topic_stats CSV.")

    topic_model_df = topic_stats_model(task_stats_meta, min_tasks=5)
    if not topic_model_df.empty:
        topic_model_path = outdir / f"topic_stats_model_k{CAMERA_READY_K}.csv"
        topic_model_df.to_csv(topic_model_path, index=False)
        print(f"[analyze_attempts] Wrote {topic_model_path}")
    else:
        print("[analyze_attempts] No topic metadata for model-level aggregation; skipping topic_stats_model CSV.")

    if want_plots:
        print("[analyze_attempts] Making plots with hard-coded camera-ready styles ...")

        apply_plot_style(heatmap_cfg.style, font_size=heatmap_cfg.font_size, palette=heatmap_cfg.palette)
        plot_heatmap_lang_model(
            summary_lm,
            value_col="pass1_pct",
            title="pass@1 (%) per model / language",
            filename=f"heatmap_pass1_k{CAMERA_READY_K}",
            outdir=outdir,
            cfg=heatmap_cfg,
        )
        plot_heatmap_lang_model(
            summary_lm,
            value_col="pass3_pct",
            title="pass@3 (%) per model / language (first 3 attempts)",
            filename=f"heatmap_pass3_k{CAMERA_READY_K}",
            outdir=outdir,
            cfg=heatmap_cfg,
        )
        plot_heatmap_lang_model(
            summary_lm,
            value_col="passk_pct",
            title=f"pass@{CAMERA_READY_K} (%) per model / language",
            filename=f"heatmap_passk_k{CAMERA_READY_K}",
            outdir=outdir,
            cfg=heatmap_cfg,
        )

        if not topic_model_df.empty:
            topic_order = (
                topic_model_df.groupby("topic")["num_tasks"].sum().sort_values(ascending=False).index.tolist()
                if "num_tasks" in topic_model_df.columns else None
            )
            plot_topic_heatmap_triptych(
                topic_model_df,
                k=CAMERA_READY_K,
                outdir=outdir,
                cfg=heatmap_cfg,
                topic_order=topic_order,
            )
            plot_heatmap_model_topic(
                topic_model_df,
                value_col="pass1_pct",
                title="pass@1 (%) per model / topic",
                filename=f"topic_heatmap_pass1_k{CAMERA_READY_K}",
                outdir=outdir,
                cfg=heatmap_cfg,
                topic_order=topic_order,
            )
            plot_heatmap_model_topic(
                topic_model_df,
                value_col="pass3_pct",
                title="pass@3 (%) per model / topic (first 3 attempts)",
                filename=f"topic_heatmap_pass3_k{CAMERA_READY_K}",
                outdir=outdir,
                cfg=heatmap_cfg,
                topic_order=topic_order,
            )
            plot_heatmap_model_topic(
                topic_model_df,
                value_col="passk_pct",
                title=f"pass@{CAMERA_READY_K} (%) per model / topic",
                filename=f"topic_heatmap_passk_k{CAMERA_READY_K}",
                outdir=outdir,
                cfg=heatmap_cfg,
                topic_order=topic_order,
            )

        apply_plot_style(error_cfg.style, font_size=error_cfg.font_size, palette=error_cfg.palette)
        plot_errors_by_model(df_attempts, outdir=outdir, cfg=error_cfg)

        if not diff_df.empty:
            apply_plot_style(difficulty_cfg.style, font_size=difficulty_cfg.font_size, palette=difficulty_cfg.palette)
            plot_difficulty_by_model(diff_df, k=CAMERA_READY_K, outdir=outdir, cfg=difficulty_cfg, value_col="pass1_pct")
            plot_difficulty_by_model(diff_df, k=CAMERA_READY_K, outdir=outdir, cfg=difficulty_cfg, value_col="pass3_pct")
            plot_difficulty_by_model(diff_df, k=CAMERA_READY_K, outdir=outdir, cfg=difficulty_cfg, value_col="passk_pct")
            plot_difficulty_triptych(diff_df, k=CAMERA_READY_K, outdir=outdir, cfg=difficulty_cfg)

        print(f"[analyze_attempts] Plots written under {outdir}")
    else:
        print("[analyze_attempts] --no-plots set; skipping plotting.")

    print("[analyze_attempts] Done.")


if __name__ == "__main__":
    main()
