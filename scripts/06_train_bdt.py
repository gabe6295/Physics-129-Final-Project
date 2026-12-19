"""Train binary XGBoost ablations and check continuum score dependence on mass."""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from scipy.stats import spearmanr
import sklearn
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
import xgboost as xgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA = (
    "source_file", "source_entry", "runNumber", "eventNumber", "channelNumber",
    "sample_group", "process", "dsid", "period", "selection_channel",
    "m_yy", "pt_yy", "trigP", "weight_base", "mcWeight",
)
PHOTON_RATIOS = ("photon1_pt_over_mgg", "photon2_pt_over_mgg", "diphoton_pt_over_mgg")
BASIC = (
    "n_jets", "n_bjets", "n_leptons", "ht_jets", "met", "ht_bjets", "ht_bjets_fraction",
    "jet1_pt", "jet2_pt", "bjet1_pt", "bjet2_pt", "lepton1_pt", "lepton2_pt",
    *PHOTON_RATIOS, "diphoton_eta",
)
ANGULAR = ("deltaR_bb", "deltaR_min_diphoton_bjet", "deltaR_min_lepton_bjet")
RECONSTRUCTION = ("best_mjj", "best_mbjj", "lepton_met_mt")
FEATURES = (*BASIC, *ANGULAR, *RECONSTRUCTION, "sphericity", "aplanarity")
FEATURE_SETS = {
    "A": BASIC,
    "B": (*BASIC, *RECONSTRUCTION),
    "C": FEATURES,
    "C_no_mass_ratios": tuple(name for name in FEATURES if name not in PHOTON_RATIOS),
}
SPLITS = ("train", "validation", "test")
CHANNELS = ("hadronic", "leptonic")
MASS_EDGES = np.arange(105.0, 161.0, 5.0)
SIDEBANDS = (("lower", 105.0, 120.0), ("upper", 130.0, 160.0))
SCORE_QUANTILES = (0.5, 0.8, 0.9)
MIN_PROFILE = 5
XGB_PARAMS = {
    "objective": "binary:logistic", "eval_metric": "logloss", "n_estimators": 500,
    "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5, "subsample": 0.8,
    "colsample_bytree": 0.8, "reg_alpha": 0, "reg_lambda": 1, "tree_method": "hist",
    "early_stopping_rounds": 30,
}


def sideband_mask(mass):
    return ((105 <= mass) & (mass < 120)) | ((130 <= mass) & (mass < 160))


def read_features(directory):
    summary = json.loads((directory / "feature_summary.json").read_text(encoding="utf-8"))
    if tuple(summary["feature_columns"]) != FEATURES or summary["btag_working_point_percent"] != 70:
        raise ValueError(f"Unexpected feature definition or b-tag working point in {directory}.")
    table = pq.read_table(directory / "features.parquet", columns=[*METADATA, *FEATURES])
    if len(table) != summary["rows_written"]:
        raise ValueError(f"Feature row count differs from summary in {directory}.")
    for name in (*FEATURES, "m_yy", "weight_base"):
        column = table[name]
        values = column.to_numpy()
        if column.null_count or np.isinf(values).any():
            raise ValueError(f"Unexpected null or infinity in {directory}, column {name}.")
    if not all(np.isfinite(table[name].to_numpy()).all() for name in ("m_yy", "weight_base")):
        raise ValueError(f"Non-finite mass or base weight in {directory}.")
    if set(table["selection_channel"].to_pylist()) - set(CHANNELS):
        raise ValueError(f"Unknown selection channel in {directory}.")
    return table, summary


def event_keys(table):
    keys = []
    for group, dsid, run, event in zip(*(table[name].to_pylist() for name in (
        "sample_group", "dsid", "runNumber", "eventNumber"
    )), strict=True):
        if event is None or run is None or (group == "nominal-mc" and not dsid):
            raise ValueError("Missing field in physical event key.")
        keys.append(("data", run, event) if group == "data" else ("mc", dsid, event))
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated physical event key. Resolve duplicate event records before training.")
    return keys


def prepare_inputs(tight, control, cap, seed):
    group = tight["sample_group"].to_numpy()
    process = tight["process"].to_numpy()
    data = group == "data"
    mc = group == "nominal-mc"
    if not np.all(data | mc) or np.any(data & (process != "collision")):
        raise ValueError("Tight features must contain collision data and nominal Higgs MC.")
    if (set(control["sample_group"].to_pylist()) != {"data"}
            or set(control["process"].to_pylist()) != {"continuum_control"}
            or not np.all(control["weight_base"].to_numpy() == 1)
            or not sideband_mask(control["m_yy"].to_numpy()).all()):
        raise ValueError("Expected unit-weight photon control data in the two diphoton sidebands.")
    tight_keys = event_keys(tight)
    control_keys = event_keys(control)
    if set(tight_keys).intersection(control_keys):
        raise ValueError("Photon-control and tight collision events overlap.")

    sidebands = data & sideband_mask(tight["m_yy"].to_numpy())
    table = pa.concat_tables([tight.filter(mc | sidebands), control])
    region = np.r_[
        np.where(data[mc | sidebands], "tight_sideband",
                 np.where(process[mc | sidebands] == "ttH", "ttH", "other_higgs")),
        np.repeat("continuum_control", len(control)),
    ]
    keys = [key for key, keep in zip(tight_keys, mc | sidebands, strict=True) if keep] + control_keys
    strata = defaultdict(list)
    for index, (sample, mode, channel) in enumerate(zip(
        region, table["process"].to_pylist(), table["selection_channel"].to_pylist(), strict=True
    )):
        strata[sample, mode, channel].append(index)

    rng = np.random.default_rng(seed)
    selected, partitions = [], []
    counts = []
    for (sample, mode, channel), indices in sorted(strata.items()):
        # Sort by identity before shuffling so a change in row order preserves the split.
        shuffled = rng.permutation(sorted(indices, key=keys.__getitem__))
        chosen = shuffled if cap is None else shuffled[:cap]
        selected.extend(chosen)
        counts.append((sample, mode, channel, len(indices), len(chosen)))
        if sample in {"ttH", "continuum_control"}:
            if len(chosen) < 5:
                raise ValueError(f"At least five events are required to split {sample} / {channel}.")
            n_train = int(round(0.60 * len(chosen)))
            n_validation = (len(chosen) - n_train) // 2
            partitions.extend(["train"] * n_train + ["validation"] * n_validation
                              + ["test"] * (len(chosen) - n_train - n_validation))
        else:
            partitions.extend(["application"] * len(chosen))

    outputs = table.take(pa.array(selected, type=pa.int64()))
    samples, split = region[selected], np.asarray(partitions)
    labels = np.where(samples == "ttH", 1, np.where(samples == "continuum_control", 0, -1))
    if any(set(labels[split == part]) != {0, 1} for part in SPLITS):
        raise ValueError("Training, validation and test each require both classifier classes.")
    return outputs, samples, split, labels, counts


def class_balanced_weights(labels):
    counts = np.bincount(labels, minlength=2)
    return len(labels) / (2 * counts[labels])


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def by_channel(mask, channels):
    yield "inclusive", mask
    for channel in CHANNELS:
        yield channel, mask & (channels == channel)


def wilson_interval(passed, total):
    if not total:
        return None, None, None
    fraction = passed / total
    z = 1.96
    denominator = 1 + z**2 / total
    center = (fraction + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(fraction * (1 - fraction) / total + z**2 / (4 * total**2)) / denominator
    return fraction, max(0., center - half), min(1., center + half)


def mass_diagnostics(out_dir, scores, reference, samples, split, channels, masses):
    profiles, correlations, cuts, thresholds = [], [], [], {}
    bins = [(float(lo), float(hi)) for lo, hi in zip(MASS_EDGES[:-1], MASS_EDGES[1:], strict=True)
            if lo < 120 or lo >= 130]
    control = samples == "continuum_control"
    for name, score in scores.items():
        thresholds[name] = np.quantile(score[control & (split == "validation")], SCORE_QUANTILES)
        regions = {"control_validation": control & (split == "validation")}
        if name == reference:
            regions.update(control_test=control & (split == "test"),
                           tight_sideband=samples == "tight_sideband")
        for region, mask in regions.items():
            for channel, cut in by_channel(mask, channels):
                mass, values = masses[cut], score[cut]
                for window, low, high in (*SIDEBANDS, ("both", 105., 160.)):
                    keep = (low <= mass) & (mass < high)
                    x, y = mass[keep], values[keep]
                    rho = (float(spearmanr(x, y).statistic)
                           if len(x) >= MIN_PROFILE and np.ptp(x) > 0 and np.ptp(y) > 0 else None)
                    correlations.append((name, region, channel, window, len(x), rho))
                windows = [("bin", lo, hi) for lo, hi in bins]
                windows.extend((*SIDEBANDS, ("both", 105., 160.)))
                for window, low, high in windows:
                    binned = values[(low <= mass) & (mass < high)]
                    size = len(binned)
                    if window == "bin":
                        quantiles = np.quantile(binned, [0.16, 0.5, 0.84]) if size >= MIN_PROFILE else [None] * 3
                        profiles.append((name, region, channel, low, high, size, *quantiles))
                    for quantile, threshold in zip(SCORE_QUANTILES, thresholds[name], strict=True):
                        passed = int(np.count_nonzero(binned >= threshold))
                        cuts.append((name, region, channel, window, low, high, quantile,
                                     threshold, size, passed, *wilson_interval(passed, size)))
    write_csv(out_dir / "mass_score_profiles.csv",
              ("model", "region", "channel", "mass_low_gev", "mass_high_gev", "entries",
               "score_q16", "score_median", "score_q84"), profiles)
    write_csv(out_dir / "mass_correlations.csv",
              ("model", "region", "channel", "sideband", "entries", "spearman_rho"), correlations)
    write_csv(out_dir / "mass_cut_efficiencies.csv",
              ("model", "region", "channel", "window", "mass_low_gev", "mass_high_gev",
               "validation_score_quantile", "score_threshold", "before", "after",
               "efficiency", "wilson_95_low", "wilson_95_high"), cuts)
    return profiles, cuts, {name: values.tolist() for name, values in thresholds.items()}


def plot_diagnostics(out_dir, reference, roc_rows, profiles, cuts):
    fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
    for name in FEATURE_SETS:
        points = [(fpr, tpr) for model, split, fpr, tpr in roc_rows
                  if model == name and split == "validation"]
        ax.plot(*np.asarray(points).T, label=name)
    ax.plot([0, 1], [0, 1], "--", color="0.6")
    ax.set(xlabel="Control acceptance", ylabel="Signal efficiency", title="Validation ROC")
    ax.legend()
    fig.savefig(out_dir / "validation_roc.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, layout="constrained")
    groups = (
        [(name, "control_validation", name) for name in FEATURE_SETS],
        [(reference, "control_test", "Control test"), (reference, "tight_sideband", "Tight sidebands")],
    )
    for col, group in enumerate(groups):
        score_ax, cut_ax = axes[:, col]
        for name, region, label in group:
            profile = [(0.5 * (lo + hi), median) for model, sample, channel, lo, hi, _, _, median, _ in profiles
                       if (model, sample, channel) == (name, region, "inclusive") and median is not None]
            acceptance = [(0.5 * (lo + hi), efficiency, lower, upper)
                          for model, sample, channel, window, lo, hi, quantile, _, n, _, efficiency, lower, upper in cuts
                          if (model, sample, channel, window, quantile) == (name, region, "inclusive", "bin", 0.8) and n]
            if profile:
                score_ax.plot(*np.asarray(profile).T, "o", label=label)
            if acceptance:
                x, y, lo, hi = np.asarray(acceptance).T
                cut_ax.errorbar(x, y, yerr=np.vstack((np.maximum(0, y - lo), np.maximum(0, hi - y))),
                                fmt="o", capsize=2, label=label)
        score_ax.set_title("Validation control" if col == 0 else f"{reference} transfer check")
        for ax in (score_ax, cut_ax):
            ax.axvspan(120, 130, color="0.9", zorder=0)
            ax.set(xlim=(105, 160), ylim=(0, 1.02))
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
        cut_ax.set_xlabel("Diphoton mass [GeV]")
    axes[0, 0].set_ylabel("Median BDT score")
    axes[1, 0].set_ylabel("Acceptance above validation 80th percentile")
    fig.savefig(out_dir / "mass_sculpting.png", dpi=150)
    plt.close(fig)


def train(stage, events, samples, split, labels, counts, params):
    values = np.column_stack([events[name].to_numpy() for name in FEATURES]).astype(np.float32)
    channels = events["selection_channel"].to_numpy()
    partitions = {part: split == part for part in SPLITS}
    train_mask, validation_mask, test_mask = (partitions[part] for part in SPLITS)
    training_weights = class_balanced_weights(labels[train_mask])
    validation_weights = class_balanced_weights(labels[validation_mask])
    model_params = {key: value for key, value in params.items() if key != "early_stopping_rounds"}
    models, model_info = {}, {}
    learning, importance = [], []
    for name, features in FEATURE_SETS.items():
        x = values[:, [FEATURES.index(feature) for feature in features]]
        print(f"Training {name} with {len(features)} features", flush=True)
        early_stop = xgb.callback.EarlyStopping(
            rounds=params["early_stopping_rounds"], metric_name="logloss",
            data_name="validation_1", save_best=True,
        )
        model = xgb.XGBClassifier(**model_params, callbacks=[early_stop])
        model.fit(x[train_mask], labels[train_mask], sample_weight=training_weights,
                  eval_set=[(x[train_mask], labels[train_mask]), (x[validation_mask], labels[validation_mask])],
                  sample_weight_eval_set=[training_weights, validation_weights], verbose=False)
        filename = f"bdt_{name}.ubj"
        model.save_model(stage / filename)
        models[name] = model
        history = model.evals_result()
        for part, dataset in (("train", "validation_0"), ("validation", "validation_1")):
            learning.extend((name, part, iteration, value)
                            for iteration, value in enumerate(history[dataset]["logloss"]))
        gain = model.get_booster().get_score(importance_type="gain")
        importance.extend((name, feature, gain.get(f"f{i}", 0.0)) for i, feature in enumerate(features))
        model_info[name] = {"file": filename, "features": features,
                            "best_iteration": int(model.best_iteration), "validation_logloss": float(model.best_score)}

    reference = min(model_info, key=lambda name: model_info[name]["validation_logloss"])
    print(f"Validation-selected reference: {reference}", flush=True)
    scores, metrics, roc_rows = {}, [], []
    for name, model in models.items():
        x = values[:, [FEATURES.index(feature) for feature in FEATURE_SETS[name]]]
        allowed = np.ones(len(events), dtype=bool) if name == reference else ~(test_mask | (samples == "tight_sideband"))
        score = np.full(len(events), np.nan)
        score[allowed] = model.predict_proba(x[allowed])[:, 1]
        if not np.isfinite(score[allowed]).all():
            raise ValueError(f"Non-finite prediction from model {name}.")
        scores[name] = score
        for part in SPLITS if name == reference else ("train", "validation"):
            mask = partitions[part]
            for channel, selection in by_channel(mask, channels):
                y, s = labels[selection], score[selection]
                signal, background = int(np.count_nonzero(y == 1)), int(np.count_nonzero(y == 0))
                auc, loss = None, None
                if signal and background:
                    auc = float(roc_auc_score(y, s))
                    loss = float(log_loss(y, s, sample_weight=class_balanced_weights(y), labels=[0, 1]))
                    if channel == "inclusive" and part != "train":
                        fpr, tpr, _ = roc_curve(y, s)
                        roc_rows.extend((name, part, a, b) for a, b in zip(fpr, tpr, strict=True))
                metrics.append((name, part, channel, signal, background, auc, loss))

    label_column = pa.array(labels, mask=labels < 0, type=pa.int8())
    fit_weights = np.zeros(len(events))
    fit_weights[train_mask] = training_weights
    assignments = events.select(METADATA)
    for name, column in (
        ("dataset", pa.array(samples)), ("split", pa.array(split)), ("label", label_column),
        ("fit_weight", pa.array(fit_weights, mask=~train_mask)),
    ):
        assignments = assignments.append_column(name, column)
    pq.write_table(assignments.filter(labels >= 0), stage / "split_assignments.parquet")
    scored = assignments
    for name, score in scores.items():
        scored = scored.append_column(f"score_{name}", pa.array(score, mask=np.isnan(score)))
    pq.write_table(scored, stage / "event_scores.parquet")

    write_csv(stage / "sample_counts.csv", ("dataset", "process", "channel", "available", "used"), counts)
    write_csv(stage / "learning_curves.csv", ("model", "split", "iteration", "balanced_logloss"), learning)
    write_csv(stage / "feature_importance.csv", ("model", "feature", "mean_gain"), importance)
    write_csv(stage / "metrics.csv", ("model", "split", "channel", "signal", "background", "auc", "balanced_logloss"), metrics)
    write_csv(stage / "roc.csv", ("model", "split", "background_efficiency", "signal_efficiency"), roc_rows)
    profiles, cuts, thresholds = mass_diagnostics(
        stage, scores, reference, samples, split, channels, events["m_yy"].to_numpy()
    )
    plot_diagnostics(stage, reference, roc_rows, profiles, cuts)
    return {
        "models": model_info,
        "validation_reference": reference,
        "reference_rule": "Minimum class-balanced validation logloss, before reading held-out metrics.",
        "split_counts": {
            part: {f"{sample}/{channel}": int(np.count_nonzero((split == part) & (samples == sample) & (channels == channel)))
                   for sample in ("ttH", "continuum_control") for channel in CHANNELS}
            for part in SPLITS
        },
        "training_weight": "Unit event weights scaled to equal total weight per class and mean one within each fitting partition.",
        "mass_diagnostic_quantiles": SCORE_QUANTILES,
        "mass_diagnostic_score_thresholds": thresholds,
        "collision_sidebands_gev": SIDEBANDS,
        "profile_minimum_entries": MIN_PROFILE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tight-features", type=Path, default=Path("data/processed/features"))
    parser.add_argument("--control-features", type=Path, default=Path("data/processed/photon_control_features"))
    parser.add_argument("--output-dir", type=Path, help="New directory for this training run.")
    parser.add_argument("--max-events-per-stratum", type=int, help="Bound each sample, process and channel for a preview.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.max_events_per_stratum is not None and args.max_events_per_stratum < 5:
        parser.error("--max-events-per-stratum must be at least 5.")
    if args.jobs < 1 or args.seed < 0:
        parser.error("--jobs must be positive and --seed must be nonnegative.")
    try:
        tight, tight_summary = read_features(PROJECT_ROOT / args.tight_features)
        control, control_summary = read_features(PROJECT_ROOT / args.control_features)
        if tight_summary["target_luminosity_fb_inverse"] != control_summary["target_luminosity_fb_inverse"]:
            raise ValueError("Tight and control inputs use different luminosity metadata.")
        preview = args.max_events_per_stratum is not None or tight_summary["subset"] or control_summary["subset"]
        default_out = Path("models/bdt_training_preview" if preview else "models/bdt_training")
        output = PROJECT_ROOT / (args.output_dir or default_out)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        inputs = prepare_inputs(tight, control, args.max_events_per_stratum, args.seed)
        params = {**XGB_PARAMS, "random_state": args.seed, "n_jobs": args.jobs}
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            summary = train(stage, *inputs, params)
            summary.update(
                subset=preview, max_events_per_stratum=args.max_events_per_stratum,
                tight_features=args.tight_features.as_posix(), control_features=args.control_features.as_posix(),
                seed=args.seed, split_fractions=dict(zip(SPLITS, (0.6, 0.2, 0.2), strict=True)),
                parameters=params, physical_weight="weight_base",
                target_luminosity_fb_inverse=tight_summary["target_luminosity_fb_inverse"],
                btag_working_point_percent=70, checked_control_tight_overlap=0,
                versions={"python": sys.version.split()[0], "numpy": np.__version__,
                          "pyarrow": pa.__version__, "matplotlib": matplotlib.__version__,
                          "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgb.__version__},
            )
            (stage / "training_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, ValueError, KeyError, xgb.core.XGBoostError) as error:
        parser.exit(1, f"BDT training failed: {error}\n")
    print(f"Saved BDT training outputs to {output}")


if __name__ == "__main__":
    main()
