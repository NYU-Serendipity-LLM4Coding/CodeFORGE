# runner/plot_dataset_stats.py
"""Plot dataset split sizes (incoming/benchmark/unverified) per language.

Paper-friendly defaults (IEEE/iJCNN two-column):
- Vector PDF output by default
- Single-column width by default
- Color-blind friendly palette (Okabe-Ito) by default
- Horizontal stacked bars by default (much more readable in a single column)

Usage (from repo root):
  python runner/plot_dataset_stats.py --fig-format pdf --fig-width column --style paper
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - runtime dependency
    matplotlib = None  # type: ignore
    plt = None  # type: ignore

def require_matplotlib() -> None:
    if matplotlib is None or plt is None:
        raise RuntimeError("Missing dependency: matplotlib. Install with `python -m pip install -r requirements.txt`.")


# Okabe-Ito palette (color-blind friendly, common in academic figures)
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


def fig_width_inches(fig_width: str) -> float:
    return {"column": 3.45, "text": 7.16}.get(fig_width, 3.45)


def resolve_palette(name: str) -> list[str]:
    n = (name or "").strip().lower()
    # Allow custom comma-separated hex colors: "#112233,#445566,..."
    if "," in n and "#" in n:
        parts = [p.strip() for p in name.split(",")]
        hexes = [p for p in parts if p.startswith("#") and len(p) in {4, 7}]
        if len(hexes) >= 2:
            return hexes
    if n in {"okabe", "okabe-ito", "okabe_ito", "okabeito"}:
        return OKABE_ITO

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


def parse_color_indices(spec: str, palette_len: int) -> list[int]:
    raw = [x.strip() for x in (spec or "").split(",") if x.strip()]
    if not raw:
        return []
    idx: list[int] = []
    for x in raw:
        try:
            idx.append(int(x))
        except Exception:
            return []
    # Accept 1-based indices (common) -> convert to 0-based
    if 0 not in idx and all(i >= 1 for i in idx) and max(idx) <= palette_len:
        idx = [i - 1 for i in idx]
    return [i % palette_len for i in idx]


def pick_bar_colors(palette: str, bar_colors: str | None, n: int) -> list[str]:
    colors = resolve_palette(palette)
    # Avoid pure black fill by default (unless user explicitly asks)
    base = [c for c in colors if c.lower() != "#000000"]
    if len(base) < 2:
        base = colors

    if bar_colors:
        if "#" in bar_colors and "," in bar_colors:
            base = resolve_palette(bar_colors)
        else:
            idx = parse_color_indices(bar_colors, len(colors))
            if idx:
                base = [colors[i] for i in idx]

    if not base:
        base = OKABE_ITO

    return [base[i % len(base)] for i in range(n)]


def apply_plot_style(style: str, font_size: int, palette: str) -> None:
    base = max(4, int(font_size))
    tick = max(4, base - 1)
    legend = max(4, base - 1)

    if style == "paper":
        matplotlib.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                "mathtext.fontset": "dejavuserif",
                "font.size": base,
                "axes.labelsize": base,
                "axes.titlesize": base,
                "xtick.labelsize": tick,
                "ytick.labelsize": tick,
                "legend.fontsize": legend,
                "axes.linewidth": 0.8,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "legend.frameon": False,
                "savefig.bbox": "tight",
                "savefig.pad_inches": 0.02,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )
    else:
        matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

    # Set default prop cycle
    try:
        from cycler import cycler
        matplotlib.rcParams["axes.prop_cycle"] = cycler(color=resolve_palette(palette))
    except Exception:
        pass


def save_figure(base_path: Path, fig_format: str = "pdf", dpi: int = 300) -> Path:
    base = base_path.with_suffix("")
    final = base.with_suffix(f".{fig_format.lower()}")
    if fig_format.lower() in {"png", "jpg", "jpeg", "tif", "tiff"}:
        plt.savefig(final, dpi=dpi)
    else:
        plt.savefig(final)
    plt.close()
    return final


def _closed_axes_box(ax: "matplotlib.axes.Axes", spine_lw: float = 0.8) -> None:
    """Make axes spines a closed box (top/right visible) for bar charts."""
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


def load_dataset_stats(stats_path: Path) -> dict[str, dict[str, int]]:
    # lang -> split -> n_tasks
    data: dict[str, dict[str, int]] = defaultdict(lambda: {"incoming": 0, "benchmark": 0, "unverified": 0})
    with stats_path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row.get("split")
            lang = row.get("lang")
            if not split or not lang or lang == "ALL":
                continue
            if split not in ("incoming", "benchmark", "unverified"):
                continue
            try:
                n_tasks = int(row.get("n_tasks", 0))
            except Exception:
                n_tasks = 0
            data[lang][split] = n_tasks
    return data


def plot_stacked_bars(
    data: dict[str, dict[str, int]],
    fig_width: str,
    orientation: str,
    palette: str,
    bar_colors: str | None,
    height_scale: float = 1.0,
    bar_thickness: float = 0.92,
    xlabel_pad: float = 0.0,
    legend_y: float | None = None,
    ylabel_pad: float = 1.0,
) -> None:
    langs = sorted(data.keys())
    benchmark = [data[lang]["benchmark"] for lang in langs]
    unverified = [data[lang]["unverified"] for lang in langs]

    # 2 series => 2 colors
    c_bm, c_un = pick_bar_colors(palette, bar_colors, 2)

    width = fig_width_inches(fig_width)
    orientation = (orientation or "horizontal").lower()

    if orientation == "vertical":
        # Vertical stacked bars (better only if you have few languages)
        height = 2.6 if fig_width == "column" else 3.0
        raw_h = min(5.2, max(height, 0.12 * len(langs) + 1.6))
        height = max(2.2, min(5.2, raw_h * float(height_scale)))
        fig, ax = plt.subplots(figsize=(width, height))
        x = range(len(langs))
        ax.bar(x, benchmark, label="benchmark", color=c_bm, edgecolor="#000000", linewidth=0.25, width=float(bar_thickness))
        ax.bar(x, unverified, bottom=benchmark, label="unverified", color=c_un, edgecolor="#000000", linewidth=0.25, width=float(bar_thickness))
        ax.set_xticks(list(x))
        ax.set_xticklabels(langs, rotation=45, ha="right")
        ax.set_ylabel("# tasks", labelpad=float(ylabel_pad))
    else:
        # Horizontal stacked bars (paper-friendly in a single column)
        raw_h = max(2.2, min(6.2, 0.18 * len(langs) + 1.0))
        height = max(2.2, min(6.2, raw_h * float(height_scale)))
        fig, ax = plt.subplots(figsize=(width, height))
        y = range(len(langs))
        ax.barh(y, benchmark, label="benchmark", color=c_bm, edgecolor="#000000", linewidth=0.25, height=float(bar_thickness))
        ax.barh(y, unverified, left=benchmark, label="unverified", color=c_un, edgecolor="#000000", linewidth=0.25, height=float(bar_thickness))
        ax.set_yticks(list(y))
        ax.set_yticklabels(langs)
        ax.set_xlabel("# tasks", labelpad=float(xlabel_pad))

    _closed_axes_box(ax)

    # Legend below, column-friendly
    # For vertical bars with rotated x tick labels, legend often needs to sit lower.
    if legend_y is None:
        legend_y_use = -0.34 if orientation == "vertical" else -0.18
    else:
        legend_y_use = float(legend_y)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, legend_y_use), ncol=2)
    fig.tight_layout()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dataset split sizes per language.")
    parser.add_argument(
        "--stats-path",
        type=str,
        default=None,
        help="Path to meta/dataset_stats.csv (default: <repo>/meta/dataset_stats.csv).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory (default: <repo>/meta).",
    )

    # Paper-friendly plot controls
    parser.add_argument("--fig-format", type=str, default="pdf", choices=["pdf", "png", "svg"])
    parser.add_argument("--fig-dpi", type=int, default=300)
    parser.add_argument("--fig-width", type=str, default="column", choices=["column", "text"])
    parser.add_argument("--style", type=str, default="paper", choices=["paper", "default"])
    parser.add_argument("--font-size", type=int, default=8)
    parser.add_argument("--palette", type=str, default="okabe", help="Discrete palette name (default: okabe).")
    parser.add_argument(
        "--bar-colors",
        type=str,
        default=None,
        help="Select specific colors (from --palette) for bars. Examples: '2,3,4' (indices) or '#..,#..,#..' (hex).",
    )
    parser.add_argument(
        "--bar-orientation",
        type=str,
        default="horizontal",
        choices=["horizontal", "vertical"],
        help="Bar orientation (default: horizontal).",
    )

    parser.add_argument(
        "--height-scale",
        type=float,
        default=1.0,
        help="Scale factor for figure height. <1.0 makes the plot shorter; >1.0 taller (default: 1.0).",
    )
    parser.add_argument(
        "--bar-thickness",
        type=float,
        default=0.92,
        help="Thickness of bars (horizontal: bar height; vertical: bar width). 1.0 => minimal/no gap (default: 0.92).",
    )
    parser.add_argument(
        "--xlabel-pad",
        type=float,
        default=0.0,
        help="Matplotlib labelpad for x-axis label. Smaller/negative moves label closer to the axis (default: 0.0).",
    )
    parser.add_argument(
        "--ylabel-pad",
        type=float,
        default=1.0,
        help="Matplotlib labelpad for y-axis label (vertical orientation). Smaller/negative moves label closer to the axis (default: 1.0).",
    )
    parser.add_argument(
        "--legend-y",
        type=float,
        default=None,
        help="Legend y anchor (bbox_to_anchor). More negative moves legend further down (default: auto).",
    )

    # Back-compat: old flag
    parser.add_argument(
        "--vertical",
        action="store_true",
        help="(Back-compat) Force vertical bars. Same as --bar-orientation vertical.",
    )

    args = parser.parse_args()
    require_matplotlib()

    # Resolve repo root based on this file location
    root = Path(__file__).resolve().parents[1]
    stats_path = Path(args.stats_path) if args.stats_path else (root / "meta" / "dataset_stats.csv")
    outdir = Path(args.outdir) if args.outdir else (root / "meta")
    outdir.mkdir(parents=True, exist_ok=True)

    apply_plot_style(args.style, font_size=args.font_size, palette=args.palette)

    data = load_dataset_stats(stats_path)
    if not data:
        raise SystemExit(f"No data found in {stats_path}")

    orientation = "vertical" if args.vertical else args.bar_orientation
    plot_stacked_bars(
        data,
        fig_width=args.fig_width,
        orientation=orientation,
        palette=args.palette,
        bar_colors=args.bar_colors,
        height_scale=float(args.height_scale),
        bar_thickness=float(args.bar_thickness),
        xlabel_pad=float(args.xlabel_pad),
        legend_y=args.legend_y,
        ylabel_pad=float(args.ylabel_pad),
    )

    out_path = outdir / "dataset_stats_stacked"
    final = save_figure(out_path, fig_format=args.fig_format, dpi=args.fig_dpi)
    print("Saved plot to", final)


if __name__ == "__main__":
    main()
