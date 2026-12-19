"""Choose two inclusive BDT score categories and check their blinded sidebands."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.optimize import brentq
from scipy.stats import random_table, spearmanr
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS = ("C", "C_no_mass_ratios")
CHANNELS = ("hadronic", "leptonic")
SIDEBANDS = (("lower", 105., 120.), ("upper", 130., 160.))
PEAK = (120., 130.)
MASS_BINS = tuple(("bin", float(lo), float(lo + 5))
                  for lo in (*range(105, 120, 5), *range(130, 160, 5)))
SHAPE_TRIALS = 10000
SHAPE_SEED = 4207
KEY_FIELDS = ("source_file", "source_entry", "runNumber", "eventNumber", "dsid",
              "m_yy", "weight_base", "selection_channel")


def in_window(mass, low, high):
    return (low <= mass) & (mass < high)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_scores(bdt_directory, training):
    filters = [("split", "in", ["validation", "test", "application"])]
    events = pq.read_table(bdt_directory / "event_scores.parquet", filters=filters)
    data = {name: events[name].to_numpy() for name in
            ("dataset", "split", "process", "selection_channel", "m_yy", "weight_base")}
    mass, weights = data["m_yy"], data["weight_base"]
    sample, split = data["dataset"], data["split"]
    data["tight"] = sample == "tight_sideband"
    data["control"] = sample == "continuum_control"
    data["signal"] = sample == "ttH"
    data["resonant"] = sample == "other_higgs"
    labeled = data["signal"] | data["control"]
    collision = data["tight"] | data["control"]
    data["validation"] = split == "validation"
    data["test"] = split == "test"
    valid_roles = np.where(labeled, data["validation"] | data["test"],
                           (data["tight"] | data["resonant"]) & (split == "application"))
    sidebands = np.logical_or.reduce([in_window(mass, lo, hi) for _, lo, hi in SIDEBANDS])
    if not np.isfinite(mass).all() or not np.isfinite(weights).all() or not valid_roles.all():
        raise ValueError("Invalid event masses, weights or sample roles in saved BDT scores.")
    if not sidebands[collision].all() or not np.all(weights[collision] == 1.):
        raise ValueError("Collision records must have unit weights and lie in the two blinded sidebands.")
    if set(data["selection_channel"]) - set(CHANNELS):
        raise ValueError("Unexpected selection channel in saved BDT scores.")

    identities = [(("data", run, event) if is_data else ("mc", dsid, event))
                  for is_data, run, event, dsid in zip(
                      collision, events["runNumber"].to_pylist(), events["eventNumber"].to_pylist(),
                      events["dsid"].to_pylist(), strict=True)]
    if any(identity[1] is None or identity[2] is None for identity in identities):
        raise ValueError("Missing physical event identity in the BDT scoring table.")
    if len(set(identities)) != len(events):
        raise ValueError("Repeated physical event keys in the BDT scoring table.")
    for part in ("validation", "test"):
        for sample_name in ("ttH", "continuum_control"):
            for channel in CHANNELS:
                mask = (split == part) & (sample == sample_name) & (data["selection_channel"] == channel)
                if mask.sum() != training["split_counts"][part][f"{sample_name}/{channel}"]:
                    raise ValueError(f"Counts disagree with BDT split for {part} / {sample_name} / {channel}.")
    return events, data


def complete_scores(events, data, scores, training, directory):
    """Score missing held-out rows using only the original model and saved features."""
    missing = np.logical_or.reduce([np.isnan(score) for score in scores.values()])
    if not missing.any():
        return
    if np.any(missing & ~(data["test"] | data["tight"])):
        raise ValueError("Only held-out control, signal and tight sideband rows may lack model scores.")
    features = tuple(dict.fromkeys(f for model in MODELS for f in training["models"][model]["features"]))
    columns = [*KEY_FIELDS, *features]
    tight_filters = [[("sample_group", "=", "nominal-mc"), ("process", "=", "ttH")]]
    tight_filters += [[("sample_group", "=", "data"), ("m_yy", ">=", low), ("m_yy", "<", high)]
                      for _, low, high in SIDEBANDS]
    tight = pq.read_table(PROJECT_ROOT / training["tight_features"] / "features.parquet",
                          columns=columns, filters=tight_filters)
    control = pq.read_table(PROJECT_ROOT / training["control_features"] / "features.parquet", columns=columns)
    source_rows = pa.concat_tables([tight, control]).to_pylist()
    by_source = {(row["source_file"], row["source_entry"]): row for row in source_rows}
    if len(by_source) != len(source_rows):
        raise ValueError("Repeated source keys while matching input features for scoring.")

    score_rows = events.select(KEY_FIELDS).to_pylist()
    for name, score in scores.items():
        indices = np.flatnonzero(np.isnan(score))
        if not len(indices):
            continue
        info = training["models"][name]
        rows = []
        for i in indices:
            scored = score_rows[i]
            original = by_source[(scored["source_file"], scored["source_entry"])]
            if any(scored[field] != original[field] for field in KEY_FIELDS):
                raise ValueError("Saved event metadata disagree with the original feature row.")
            rows.append(original)
        values = np.asarray([[row[feature] for feature in info["features"]] for row in rows], dtype=np.float32)
        model = xgb.Booster()
        model.load_model(directory / info["file"])
        model.set_param({"nthread": 2})
        score[indices] = model.inplace_predict(values, iteration_range=(0, info["best_iteration"] + 1))


def continuum_transfer(totals):
    """Use the pooled sideband count ratio to fix a shared exponential slope."""
    if min(totals) <= 0:
        raise ValueError("Both tight sidebands must contain events to estimate continuum transfer.")

    def integral(lo, hi, slope):
        if slope == 0:
            return hi - lo
        return math.exp(slope * (lo - 125.)) * math.expm1(slope * (hi - lo)) / slope

    def residual(slope):
        lower, upper = [integral(lo, hi, slope) for _, lo, hi in SIDEBANDS]
        return math.log(upper / lower) - math.log(totals[1] / totals[0])

    slope = brentq(residual, -1., 1.)
    transfer = integral(*PEAK, slope) / sum(integral(lo, hi, slope) for _, lo, hi in SIDEBANDS)
    return float(slope), float(transfer)


def asimov_q(signal, background):
    return max(0., 2. * ((signal + background) * math.log1p(signal / background) - signal))


def scan_categories(data, scores, training, minimum):
    mass, weights = data["m_yy"], data["weight_base"]
    peak = in_window(mass, *PEAK)
    validation_signal = data["signal"] & data["validation"]
    signal = validation_signal & peak
    resonant = data["resonant"] & peak
    control = data["control"] & data["validation"]
    side_masks = [in_window(mass, lo, hi) for _, lo, hi in SIDEBANDS]
    tight_counts = np.asarray([(data["tight"] & side).sum() for side in side_masks], dtype=int)
    control_sides = [control & side for side in side_masks]
    if not signal.any() or not resonant.any() or any(not side.any() for side in control_sides):
        raise ValueError("The scan requires validation signal, resonant MC and validation control in both sidebands.")
    slope, transfer = continuum_transfer(tight_counts)

    # Expand only the validation ttH contribution using its own channel's split fraction.
    scales, signal_weights = {}, weights.copy()
    for channel in CHANNELS:
        counts = [part[f"ttH/{channel}"] for part in training["split_counts"].values()]
        mask = validation_signal & (data["selection_channel"] == channel)
        if counts and sum(counts):
            if not mask.any():
                raise ValueError(f"Missing validation signal in the {channel} channel.")
            scales[channel] = sum(counts) / int(mask.sum())
            signal_weights[mask] *= scales[channel]

    inclusive_signal = signal_weights[signal].sum()
    inclusive_resonant = weights[resonant].sum()
    if inclusive_signal <= 0 or inclusive_resonant < 0:
        raise ValueError("Nonphysical inclusive signed MC yields in the peak window.")
    inclusive_z = math.sqrt(asimov_q(inclusive_signal, inclusive_resonant + tight_counts.sum() * transfer))
    scans, winners = [], {}
    for name, score in scores.items():
        if not np.isfinite(score[control | signal | resonant]).all():
            raise ValueError(f"Missing optimization scores for {name}.")
        thresholds, multiplicities = np.unique(score[control], return_counts=True)
        percentiles = 100. * (np.cumsum(multiplicities) - multiplicities) / multiplicities.sum()
        candidates = []
        for percentile, threshold in zip(percentiles, thresholds, strict=True):
            high = score >= threshold
            row = {"model": name, "control_percentile": float(percentile), "threshold": float(threshold)}
            q_values, eligible = [], True
            for label, category in (("low", ~high), ("high", high)):
                expected = [float(total * category[side].mean())
                            for total, side in zip(tight_counts, control_sides, strict=True)]
                s = float(signal_weights[category & signal].sum())
                h = float(weights[category & resonant].sum())
                continuum = sum(expected) * transfer
                physical = s >= 0 and h >= 0 and continuum + h > 0
                eligible &= bool(physical and min(expected) >= minimum)
                q_values.append(asimov_q(s, continuum + h) if physical else None)
                row.update({f"{label}_signal": s, f"{label}_resonant": h, f"{label}_continuum": continuum,
                            f"{label}_expected_lower": expected[0], f"{label}_expected_upper": expected[1]})
            row["passes_scan_requirements"] = eligible
            row["combined_z_asimov"] = math.sqrt(sum(q_values)) if None not in q_values else None
            candidates.append(row)
        valid = [row for row in candidates if row["passes_scan_requirements"]]
        if not valid:
            raise ValueError(f"No eligible category cut for {name} at the requested sideband minimum.")
        winners[name] = max(valid, key=lambda row: row["combined_z_asimov"])
        scans.extend(candidates)
    settings = {"inclusive_z_asimov": inclusive_z, "tight_sideband_counts": tight_counts.tolist(),
                "validation_control_counts": [int(side.sum()) for side in control_sides],
                "continuum_slope_per_gev": slope, "continuum_peak_to_sideband_ratio": transfer,
                "validation_signal_scales": scales}
    return scans, winners, settings, signal_weights


def fraction_interval(passed, total):
    if not total:
        return None, None, None
    fraction, z = passed / total, 1.96
    denominator = 1 + z**2 / total
    center = (fraction + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(fraction * (1 - fraction) / total + z**2 / (4 * total**2)) / denominator
    return fraction, max(0., center - half), min(1., center + half)


def shape_pvalue(high, totals, rng):
    """Compare high and low category shapes conditional on each mass-bin total."""
    totals, high = np.asarray(totals), np.asarray(high)
    keep = totals > 0
    totals, high = totals[keep], high[keep]
    if len(totals) < 2 or not (0 < high.sum() < totals.sum()):
        return None
    margins = np.array([high.sum(), (totals - high).sum()])
    expectation = margins[:, None] * totals[None, :] / totals.sum()
    observed = np.vstack((high, totals - high))
    statistic = ((observed - expectation)**2 / expectation).sum()
    draws = random_table.rvs(margins, totals, size=SHAPE_TRIALS, random_state=rng)
    simulated = ((draws - expectation)**2 / expectation).sum(axis=(1, 2))
    return float((1 + np.count_nonzero(simulated >= statistic - 1e-12)) / (SHAPE_TRIALS + 1))


def check_sidebands(data, scores, winners, minimum):
    rows, metrics = [], []
    rng = np.random.default_rng(SHAPE_SEED)
    for name, score in scores.items():
        threshold = winners[name]["threshold"]
        high = score >= threshold
        regions = {"tight_sideband": data["tight"], "control_test": data["control"] & data["test"]}
        for region, mask in regions.items():
            for channel in ("inclusive", *CHANNELS):
                select = mask if channel == "inclusive" else mask & (data["selection_channel"] == channel)
                mass, kept = data["m_yy"][select], high[select]
                totals, counts, support = [], [], []
                for label, lo, hi in (*MASS_BINS, *SIDEBANDS, ("both", 105., 160.)):
                    part = in_window(mass, lo, hi)
                    total, n_high = int(part.sum()), int(kept[part].sum())
                    n_low = total - n_high
                    fraction, lower, upper = fraction_interval(n_high, total)
                    if label == "bin":
                        totals.append(total)
                        counts.append(n_high)
                    if label in {"lower", "upper"}:
                        support.extend((n_low, n_high))
                    rows.append(dict(model=name, region=region, channel=channel, mass_region=label,
                                     mass_low_gev=lo, mass_high_gev=hi, low_score=n_low, high_score=n_high,
                                     total=total, high_fraction=fraction, wilson_95_low=lower, wilson_95_high=upper))
                rho = (float(spearmanr(mass, score[select]).statistic)
                       if len(mass) >= 5 and np.ptp(mass) > 0 and np.ptp(score[select]) > 0 else None)
                metrics.append(dict(model=name, region=region, channel=channel, entries=len(mass),
                                    score_mass_spearman=rho, binned_shape_pvalue=shape_pvalue(counts, totals, rng),
                                    minimum_count_in_category_and_sideband=min(support),
                                    meets_minimum_tight_counts=min(support) >= minimum
                                    if region == "tight_sideband" and channel == "inclusive" else None))
    return rows, metrics


def component_yields(data, categories, signal_weights, winners):
    """Record signed peak-window yields and squared MC weights by production mode."""
    peak = in_window(data["m_yy"], *PEAK)
    processes = sorted(set(data["process"][data["resonant"]]))
    rows = []
    for name, category in categories.items():
        for label in ("low", "high"):
            group = peak & (category == label)
            records = [("ttH", data["signal"] & data["validation"], signal_weights)]
            records.extend((mode, data["resonant"] & (data["process"] == mode), data["weight_base"])
                           for mode in processes)
            for process, sample, weights in records:
                selected = weights[group & sample]
                rows.append(dict(model=name, category=label, process=process, mc_entries=len(selected),
                                 expected_yield=float(selected.sum()), mc_sumw2=float(np.square(selected).sum())))
            rows.append(dict(model=name, category=label, process="continuum", mc_entries=None,
                             expected_yield=winners[name][f"{label}_continuum"], mc_sumw2=None))
    return rows


def plot_results(directory, scans, winners, settings, closure):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for name, winner in winners.items():
        rows = [r for r in scans if r["model"] == name and r["passes_scan_requirements"]]
        line, = ax.plot([r["control_percentile"] for r in rows],
                        [r["combined_z_asimov"] for r in rows], label=name)
        ax.plot(winner["control_percentile"], winner["combined_z_asimov"], "o", color=line.get_color())
    ax.axhline(settings["inclusive_z_asimov"], linestyle="--", color="0.5", label="Inclusive")
    ax.set(xlabel="Validation-control score percentile", ylabel="Counting sensitivity [Asimov Z]")
    ax.legend()
    fig.savefig(directory / "threshold_scan.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout="constrained")
    for name, ax in zip(MODELS, axes, strict=True):
        for region, label in (("tight_sideband", "Tight sidebands"), ("control_test", "Control test")):
            rows = [r for r in closure if (r["model"], r["region"], r["channel"], r["mass_region"]) ==
                    (name, region, "inclusive", "bin") and r["total"]]
            x = np.array([(r["mass_low_gev"] + r["mass_high_gev"]) / 2 for r in rows])
            y, lo, hi = (np.array([r[field] for r in rows])
                         for field in ("high_fraction", "wilson_95_low", "wilson_95_high"))
            ax.errorbar(x, y, yerr=np.vstack((np.maximum(0, y - lo), np.maximum(0, hi - y))),
                        fmt="o", capsize=2, label=label)
        ax.axvspan(*PEAK, color="0.9", zorder=0)
        ax.set(title=name, xlabel="Diphoton mass [GeV]", xlim=(105, 160), ylim=(0, 1.03))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Fraction in high-score category")
    fig.savefig(directory / "sideband_closure.png", dpi=150)
    plt.close(fig)


def run(stage, directory, training, minimum):
    events, data = read_scores(directory, training)
    scores = {name: events[f"score_{name}"].to_numpy().copy() for name in MODELS}
    scans, winners, settings, signal_weights = scan_categories(data, scores, training, minimum)
    # Only consult the event-level tight or test scores after both cuts are chosen.
    complete_scores(events, data, scores, training, directory)
    if any(not np.all(np.isfinite(score) & (score >= 0.) & (score <= 1.)) for score in scores.values()):
        raise ValueError("Invalid model score in category assignments.")
    closure, diagnostics = check_sidebands(data, scores, winners, minimum)
    categories = {name: np.where(scores[name] >= winner["threshold"], "high", "low")
                  for name, winner in winners.items()}
    for name in MODELS:
        score_name = f"score_{name}"
        events = events.set_column(events.schema.get_field_index(score_name), score_name, pa.array(scores[name]))
        events = events.append_column(f"category_{name}", pa.array(categories[name]))
    events = events.drop_columns([name for name in events.column_names
                                  if name.startswith("score_") and name[6:] not in MODELS])
    pq.write_table(events, stage / "category_assignments.parquet")
    write_table(stage / "category_scan.csv", scans)
    write_table(stage / "category_yields.csv", component_yields(data, categories, signal_weights, winners))
    write_table(stage / "sideband_counts.csv", closure)
    write_table(stage / "mass_sculpting.csv", diagnostics)
    plot_results(stage, scans, winners, settings, closure)
    for name, winner in winners.items():
        tight = next(row for row in diagnostics if (row["model"], row["region"], row["channel"]) ==
                     (name, "tight_sideband", "inclusive"))
        print(f"{name}: cut {winner['threshold']:.6f}, counting Z {winner['combined_z_asimov']:.3f}, "
              f"minimum observed tight count {tight['minimum_count_in_category_and_sideband']}")
        if not tight["meets_minimum_tight_counts"]:
            print(f"Review {name}: an observed tight category/sideband is below {minimum} events.")
    return {**settings, "models": winners, "baseline": MODELS[0], "assigned_rows": len(events),
            "tight_inclusive_closure": [row for row in diagnostics
                                       if row["region"] == "tight_sideband" and row["channel"] == "inclusive"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdt-dir", type=Path, default=Path("models/bdt_training"))
    parser.add_argument("--output-dir", type=Path, help="New category optimization output directory.")
    parser.add_argument("--min-sideband-events", type=int, default=20,
                        help="Expected events required per score category in each sideband (default 20).")
    args = parser.parse_args()
    if args.min_sideband_events < 1:
        parser.error("--min-sideband-events must be positive.")
    try:
        directory = PROJECT_ROOT / args.bdt_dir
        training = json.loads((directory / "training_summary.json").read_text(encoding="utf-8"))
        if training["collision_sidebands_gev"] != [list(sideband) for sideband in SIDEBANDS]:
            raise ValueError("The BDT bundle uses different sideband definitions.")
        subset = training["subset"]
        default = "results/category_optimization_preview" if subset else "results/category_optimization"
        output = PROJECT_ROOT / (args.output_dir or Path(default))
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            summary = run(stage, directory, training, args.min_sideband_events)
            summary.update(
                bdt_dir=args.bdt_dir.as_posix(), subset=subset, sidebands_gev=SIDEBANDS, peak_window_gev=PEAK,
                min_sideband_events=args.min_sideband_events, category_rule="high if score >= threshold; low otherwise",
                scan_thresholds="Distinct validation-control scores. Percentile is the fraction strictly below the threshold.",
                shape_trials=SHAPE_TRIALS, shape_seed=SHAPE_SEED,
                scan_metric="Combined two-category known-background Asimov counting significance",
                continuum_model="Pooled tight sideband exponential, allocated by validation-control acceptance in each sideband",
                target_luminosity_fb_inverse=training["target_luminosity_fb_inverse"],
                versions={"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__,
                          "matplotlib": matplotlib.__version__, "scipy": scipy.__version__, "xgboost": xgb.__version__},
            )
            (stage / "category_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, ValueError, KeyError, xgb.core.XGBoostError) as error:
        parser.exit(1, f"Category optimization failed: {error}\n")
    print(f"Saved category optimization to {output}")


if __name__ == "__main__":
    main()
