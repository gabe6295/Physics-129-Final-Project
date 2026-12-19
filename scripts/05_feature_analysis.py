"""Plot feature coverage, signed yields, and sideband-safe mass diagnostics."""

from __future__ import annotations

import argparse
import csv
from itertools import combinations_with_replacement
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MASS_RANGE = (105.0, 160.0)
DEFAULT_BLIND = (120.0, 130.0)
COUNT_FEATURES = {"n_jets", "n_bjets", "n_leptons"}
AGGREGATES = ("collision", "ttH", "other_higgs")
LABELS = {"collision": "Collision data", "ttH": "ttH", "other_higgs": "Other nominal Higgs"}
COLORS = {"collision": "#252525", "ttH": "#2061a5", "other_higgs": "#b85318"}
METADATA = ("source_file", "sample_group", "process", "selection_channel", "weight_base", "m_yy")
MIN_PAIRS = 5


def read_input(input_dir, matches, cap):
    summary = json.loads((input_dir / "feature_summary.json").read_text(encoding="utf-8"))
    features = tuple(summary["feature_columns"])
    if len(features) != 25 or len(set(features)) != 25 or set(features) & set(summary["metadata_columns"]):
        raise ValueError("The feature summary must contain 25 distinct, non-metadata columns.")

    chunks, sources = [], []
    with pq.ParquetFile(input_dir / "features.parquet") as source:
        offsets = np.cumsum([0, *(source.metadata.row_group(i).num_rows
                                  for i in range(source.num_row_groups))])
        expected_rows = sum(item["feature_rows"] for item in summary["files"])
        if source.metadata.num_rows != expected_rows or summary["rows_written"] != expected_rows:
            raise ValueError("Feature row counts differ between the Parquet file and summary.")
        start = 0
        for item in summary["files"]:
            count = item["feature_rows"]
            end = start + count
            if count and (not matches or any(term.casefold() in item["output"].casefold() for term in matches)):
                stop = min(end, start + cap) if cap is not None else end
                for index in np.flatnonzero((offsets[:-1] < stop) & (offsets[1:] > start)):
                    lower = max(start, offsets[index])
                    upper = min(stop, offsets[index + 1])
                    chunk = source.read_row_group(int(index), columns=[*METADATA, *features]).slice(
                        int(lower - offsets[index]), int(upper - lower)
                    )
                    if any(name != item["source_file"] for name in chunk["source_file"].to_pylist()):
                        raise ValueError(f"Feature row provenance disagrees with {item['output']}.")
                    chunks.append(chunk)
                sources.append({"output": item["output"], "rows_analyzed": stop - start})
            start = end
    if not chunks:
        raise ValueError("No feature rows match the requested input.")
    table = pa.concat_tables(chunks)
    values = {name: table[name].to_numpy() for name in (*METADATA, *features) if name != "source_file"}
    if not np.isfinite(values["weight_base"]).all() or not np.isfinite(values["m_yy"]).all():
        raise ValueError("Feature metadata contains a non-finite mass or base weight.")
    if any(np.isinf(values[name]).any() for name in features):
        raise ValueError("Infinite feature value encountered.")
    return features, values, summary, sources


def sample_masks(values):
    process, group = values["process"], values["sample_group"]
    data = group == "data"
    mc = group == "nominal-mc"
    samples = {
        "collision": data,
        "ttH": mc & (process == "ttH"),
        "other_higgs": mc & (process != "ttH"),
    }
    for mode in sorted(set(process[mc]) - {"ttH"}):
        samples[f"process:{mode}"] = mc & (process == mode)
    return samples


def feature_edges(name, x, bins):
    finite = x[np.isfinite(x)]
    if not finite.size:
        return None
    lo, hi = finite.min(), finite.max()
    if name in COUNT_FEATURES:
        return np.arange(lo - 0.5, hi + 1.5)
    if lo == hi:
        width = max(0.5, abs(lo) * 0.05)
        lo, hi = lo - width, hi + width
    return np.linspace(lo, hi, bins + 1)


def pearson(x, y):
    finite = np.isfinite(x) & np.isfinite(y)
    a, b = x[finite], y[finite]
    n = len(a)
    if n < MIN_PAIRS or np.ptp(a) == 0 or np.ptp(b) == 0:
        return n, np.nan
    a, b = a - a.mean(), b - b.mean()
    return n, float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def grid(title):
    fig, axes = plt.subplots(5, 5, figsize=(15, 12), layout="constrained")
    fig.suptitle(title)
    return fig, axes.flat


def save_figure(fig, path):
    fig.savefig(path, dpi=115)
    plt.close(fig)


def distribution_figures(path, channel, features, histograms, title_suffix):
    for names, label in [(("collision",), "collision"), (("ttH", "other_higgs"), "nominal_mc")]:
        if not any(sample in names for sample, _ in histograms):
            continue
        fig, axes = grid(f"{channel.capitalize()} | {label.replace('_', ' ')} signed yield per bin{title_suffix}")
        for ax, feature in zip(axes, features, strict=True):
            plotted = False
            for sample in names:
                record = histograms.get((sample, feature))
                if record is None:
                    continue
                edges, count, sumw, sumw2 = record
                if not count.sum():
                    continue
                ax.stairs(sumw, edges, color=COLORS[sample], label=LABELS[sample])
                occupied = count > 0
                ax.errorbar(((edges[:-1] + edges[1:]) / 2)[occupied], sumw[occupied],
                            yerr=np.sqrt(sumw2[occupied]), fmt="none", color=COLORS[sample], alpha=0.65)
                plotted = True
            ax.set_title(feature, fontsize=9)
            ax.tick_params(labelsize=7)
            if not plotted:
                ax.text(0.5, 0.5, "No defined values", transform=ax.transAxes, ha="center", fontsize=8)
            elif feature == features[0]:
                ax.legend(fontsize=7)
        save_figure(fig, path / f"distributions_{channel}_{label}.png")


def correlation_figure(path, channel, features, matrices, title_suffix):
    if not matrices:
        return
    fig, axes = plt.subplots(1, len(matrices), figsize=(5.6 * len(matrices), 6.1),
                             squeeze=False, layout="constrained")
    fig.suptitle(f"{channel.capitalize()} | pairwise Pearson correlations{title_suffix}")
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#ededed")
    for ax, (sample, matrix) in zip(axes.flat, matrices.items(), strict=True):
        plotted = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap)
        ax.set_title(LABELS[sample])
        ax.set_xticks(range(len(features)), features, rotation=90, fontsize=6)
        ax.set_yticks(range(len(features)), features, fontsize=6)
    fig.colorbar(plotted, ax=list(axes.flat), shrink=0.73, label="Pearson r")
    save_figure(fig, path / f"correlations_{channel}.png")


def mass_figure(path, channel, features, points, blind, title_suffix):
    if not points:
        return
    fig, axes = grid(f"{channel.capitalize()} | feature median versus diphoton mass [GeV]{title_suffix}")
    for ax, feature in zip(axes, features, strict=True):
        ax.axvspan(*blind, color="#d6d6d6", alpha=0.5, linewidth=0)
        ax.set_xlim(*MASS_RANGE)
        ax.set_title(feature, fontsize=9)
        ax.tick_params(labelsize=7)
        for sample in AGGREGATES:
            rows = points.get((sample, feature), ())
            if not rows:
                continue
            x, median, lo, hi = np.asarray(rows).T
            ax.errorbar(x, median, yerr=(median - lo, hi - median), fmt="o", ms=2.5,
                        color=COLORS[sample], label=LABELS[sample])
        if feature == features[0] and ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    save_figure(fig, path / f"mass_dependence_{channel}.png")


def analyze(stage, features, values, bins, blind, subset):
    plots = stage / "figures"
    plots.mkdir()
    samples = sample_masks(values)
    weights, mass = values["weight_base"], values["m_yy"]
    mass_edges = np.unique(np.r_[np.arange(105, 161, 5), blind])
    edges = {feature: feature_edges(feature, values[feature], bins) for feature in features}
    coverage_rows, weight_rows, histogram_rows = [], [], []
    correlation_rows, mass_correlation_rows, mass_rows = [], [], []
    title_suffix = " (preview)" if subset else ""
    selected_channel = values["selection_channel"]
    for channel, channel_mask in (("inclusive", np.ones(len(weights), dtype=bool)),
                                  ("hadronic", selected_channel == "hadronic"),
                                  ("leptonic", selected_channel == "leptonic")):
        plots_hist, matrices, plots_mass = {}, {}, {}
        for sample, sample_mask in samples.items():
            mask = sample_mask & channel_mask
            if not mask.any():
                continue
            n = int(mask.sum())
            w, m = weights[mask], mass[mask]
            weight_rows.append((sample, channel, n, int((w < 0).sum()), w.sum(), np.dot(w, w)))
            x = {name: values[name][mask] for name in features}
            low_side = (m >= MASS_RANGE[0]) & (m < blind[0])
            high_side = (m >= blind[1]) & (m <= MASS_RANGE[1])
            mass_mask = low_side | high_side if sample == "collision" else (
                (m >= MASS_RANGE[0]) & (m <= MASS_RANGE[1])
            )
            regions = [("lower_sideband", low_side), ("upper_sideband", high_side)]
            if sample != "collision":
                regions.append(("full_mass_range", mass_mask))
            for name in features:
                finite = np.isfinite(x[name])
                defined = int(finite.sum())
                coverage_rows.append((sample, channel, name, n, defined, n - defined, defined / n))
                if edges[name] is not None:
                    dw, bw = x[name][finite], w[finite]
                    counts = np.histogram(dw, bins=edges[name])[0]
                    sumw = np.histogram(dw, bins=edges[name], weights=bw)[0]
                    sumw2 = np.histogram(dw, bins=edges[name], weights=bw**2)[0]
                    histogram_rows.extend(
                        (sample, channel, name, lo, hi, count, y, variance)
                        for lo, hi, count, y, variance in zip(
                            edges[name][:-1], edges[name][1:], counts, sumw, sumw2, strict=True
                        )
                    )
                    if sample in AGGREGATES:
                        plots_hist[sample, name] = (edges[name], counts, sumw, sumw2)
                for region, inside in regions:
                    pairs, r = pearson(x[name][inside], m[inside])
                    mass_correlation_rows.append((sample, channel, region, name, pairs, r))
                for i, (lo, hi) in enumerate(zip(mass_edges[:-1], mass_edges[1:], strict=True)):
                    if sample == "collision" and lo >= blind[0] and hi <= blind[1]:
                        continue
                    upper = m <= hi if i == len(mass_edges) - 2 else m < hi
                    inside = mass_mask & (m >= lo) & upper
                    hits = finite & inside
                    count = int(hits.sum())
                    q16, median, q84 = np.percentile(x[name][hits], (16, 50, 84)) if count >= MIN_PAIRS else (
                        np.nan, np.nan, np.nan
                    )
                    mass_rows.append((sample, channel, name, lo, hi, int(inside.sum()), count, q16, median, q84))
                    if sample in AGGREGATES and count >= MIN_PAIRS:
                        plots_mass.setdefault((sample, name), []).append(((lo + hi) / 2, median, q16, q84))
            matrix = np.full((len(features), len(features)), np.nan)
            for i, j in combinations_with_replacement(range(len(features)), 2):
                first, second = features[i], features[j]
                pairs, r = pearson(x[first], x[second])
                correlation_rows.append((sample, channel, first, second, pairs, r))
                matrix[i, j] = matrix[j, i] = r
            if sample in AGGREGATES:
                matrices[sample] = matrix
        distribution_figures(plots, channel, features, plots_hist, title_suffix)
        correlation_figure(plots, channel, features, matrices, title_suffix)
        mass_figure(plots, channel, features, plots_mass, blind, title_suffix)
    write_csv(stage / "sample_yields.csv",
              ("sample", "channel", "entries", "negative_weights", "sumw", "sumw2"), weight_rows)
    write_csv(stage / "feature_coverage.csv",
              ("sample", "channel", "feature", "entries", "defined", "undefined", "defined_fraction"),
              coverage_rows)
    write_csv(stage / "feature_histograms.csv",
              ("sample", "channel", "feature", "bin_low", "bin_high", "entries", "sumw", "sumw2"),
              histogram_rows)
    write_csv(stage / "feature_correlations.csv",
              ("sample", "channel", "feature_a", "feature_b", "finite_pairs", "pearson_r"), correlation_rows)
    write_csv(stage / "mass_correlations.csv",
              ("sample", "channel", "mass_region", "feature", "finite_pairs", "pearson_r"),
              mass_correlation_rows)
    write_csv(stage / "mass_profiles.csv",
              ("sample", "channel", "feature", "mass_low_gev", "mass_high_gev", "entries",
               "defined", "q16", "median", "q84"), mass_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--output-dir", type=Path, help="New directory for diagnostics.")
    parser.add_argument("--match", action="append", default=[], help="Select source filenames by substring.")
    parser.add_argument("--max-entries-per-file", type=int, help="Limit the preview per source file.")
    parser.add_argument("--bins", type=int, default=20, help="Shared bin count for continuous features.")
    parser.add_argument("--blind-window", nargs=2, type=float, default=DEFAULT_BLIND,
                        metavar=("LOW", "HIGH"), help="Collision mass interval excluded, in GeV.")
    args = parser.parse_args()
    cap = args.max_entries_per_file
    if args.bins < 1 or (cap is not None and cap < 1):
        parser.error("Bin count and entry limit must be positive.")
    if not MASS_RANGE[0] < args.blind_window[0] < args.blind_window[1] < MASS_RANGE[1]:
        parser.error("The blind window must lie strictly inside the 105 to 160 GeV analysis range.")
    try:
        features, values, upstream, sources = read_input(PROJECT_ROOT / args.input_dir, args.match, cap)
        subset = bool(upstream["subset"] or args.match or cap is not None)
        name = "feature_analysis_preview" if subset else "feature_analysis"
        output = PROJECT_ROOT / (args.output_dir or Path("results") / name)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "diagnostics"
            stage.mkdir()
            analyze(stage, features, values, args.bins, args.blind_window, subset)
            summary = {
                "input_dir": args.input_dir.as_posix(), "subset": subset,
                "rows_analyzed": len(values["weight_base"]), "files": sources,
                "target_luminosity_fb_inverse": upstream["target_luminosity_fb_inverse"],
                "feature_columns": features, "continuous_feature_bins": args.bins,
                "mass_range_gev": MASS_RANGE,
                "collision_excluded_mass_interval_gev": args.blind_window,
                "collision_interval_convention": "Exclude lower edge inclusive, upper edge exclusive",
                "mass_profile_errorbars": "Unweighted 16th to 84th percentiles",
                "histogram_weights": "Signed base weights, errors sqrt(sumw2)",
                "correlations": "Unweighted Pearson with pairwise finite rows",
                "minimum_entries_for_correlation_or_profile": MIN_PAIRS,
                "software": {"numpy": np.__version__, "matplotlib": matplotlib.__version__,
                             "pyarrow": pa.__version__},
            }
            (stage / "analysis_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            stage.rename(output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Feature analysis failed: {error}\n")
    print(f"Analyzed {summary['rows_analyzed']:,} events. Diagnostics saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
