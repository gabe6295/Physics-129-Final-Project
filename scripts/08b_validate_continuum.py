"""Test the blinded diphoton extrapolation on a disjoint photon control."""

from __future__ import annotations

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb
from scipy.optimize import minimize
from scipy.stats import chi2

from mass_model_common import (
    CATEGORIES, CONTINUUM_NORM_BOUND, CONTINUUM_SHAPE_BOUND, PEAK, SIDEBANDS,
    continuum, poisson_half_deviance,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEYS = ("runNumber", "eventNumber")
CONTROL = "continuum_control"
DOUBLE_FAIL = "continuum_double_fail"
NEAR_SIDEBANDS = ((115., 120.), (130., 135.))
mass = import_module("08_mass_modeling")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_control(feature_dir, category_dir, edges, side, threshold):
    """Reconcile the sideband roster and apply the frozen BDT to the control."""
    features = read_json(feature_dir / "feature_summary.json")
    selection = read_json(PROJECT_ROOT / features["input_dir"] / "selection_summary.json")
    region = selection["selection"]["region"]
    categories = read_json(category_dir / "category_summary.json")
    if (features["subset"] or selection["subset"] or categories["subset"]
            or features["btag_working_point_percent"] != 70
            or region not in (CONTROL, DOUBLE_FAIL)
            or selection["selection"]["excluded_mass_interval_gev"] is not None
            or selection["control_tight_overlap"] != 0
            or categories["baseline"] != "C" or categories["models"]["C"]["threshold"] != threshold
            or [tuple(row[1:]) for row in categories["sidebands_gev"]] != list(SIDEBANDS)):
        raise ValueError("Expected the complete disjoint control and matching frozen BDT C bundles.")

    bdt_dir = PROJECT_ROOT / categories["bdt_dir"]
    info = read_json(bdt_dir / "training_summary.json")["models"]["C"]
    table = pq.read_table(feature_dir / "features.parquet", columns=[
        *KEYS, "sample_group", "process", "weight_base", "selection_channel", "m_yy", *info["features"],
    ])
    masses = table["m_yy"].to_numpy()
    in_peak = (PEAK[0] <= masses) & (masses < PEAK[1])
    if (len(table) != selection["entries_selected"] or len(table) != features["rows_written"]
            or in_peak.sum() != selection["control_peak_entries_selected"]
            or not np.all((edges[0] <= masses) & (masses < edges[-1]))
            or set(table["sample_group"].to_pylist()) != {"data"}
            or set(table["process"].to_pylist()) != {region}
            or not np.all(table["weight_base"].to_numpy() == 1.)):
        raise ValueError("Invalid full-range control feature table.")

    assignments = pq.read_table(bdt_dir / "event_scores.parquet", columns=[
        *KEYS, "selection_channel", "m_yy", "split", "score_C",
    ], filters=[("dataset", "=", CONTROL)])
    saved = {tuple(r[k] for k in KEYS): r for r in assignments.to_pylist()}
    event_keys = list(zip(*(table[k].to_pylist() for k in KEYS), strict=True))
    if len(set(event_keys)) != len(event_keys) or len(saved) != len(assignments):
        raise ValueError("Duplicate control event keys.")
    if region == CONTROL:
        if set(key for key, peak in zip(event_keys, in_peak, strict=True) if not peak) != set(saved):
            raise ValueError("One-tight control keys disagree with the frozen sidebands.")
    elif not set(event_keys).isdisjoint(saved):
        raise ValueError("The zero-tight control overlaps the BDT training bundle.")

    values = np.column_stack([table[name].to_numpy() for name in info["features"]]).astype(np.float32)
    booster = xgb.Booster()
    booster.load_model(bdt_dir / info["file"])
    booster.set_param({"nthread": 2})
    scores = booster.inplace_predict(values, iteration_range=(0, info["best_iteration"] + 1))
    if not np.all(np.isfinite(scores) & (0. <= scores) & (scores <= 1.)):
        raise ValueError("Invalid frozen model scores.")
    channel = table["selection_channel"].to_numpy()
    split = np.full(len(table), "peak", dtype="U10")
    if region == CONTROL:
        for i in np.flatnonzero(~in_peak):
            old = saved[event_keys[i]]
            if (old["selection_channel"] != channel[i] or abs(old["m_yy"] - masses[i]) > 1e-10
                    or old["split"] not in ("train", "validation", "test")):
                raise ValueError("Full control and original sideband metadata disagree.")
            split[i] = old["split"]
            if old["score_C"] is not None and (abs(old["score_C"] - scores[i]) > 1e-6
                                              or (old["score_C"] >= threshold) != (scores[i] >= threshold)):
                raise ValueError("Frozen model scoring disagrees with the saved control assignment.")
    else:
        split[~in_peak] = "test"

    # The original split was stratified by channel. Average the exact
    # channel fractions with each category's control sideband mixture.
    fractions = {name: float(np.mean(split[(~in_peak) & (channel == name)] == "test"))
                 for name in np.unique(channel)}
    grouped = {}
    for category, keep in zip(CATEGORIES, (scores < threshold, scores >= threshold), strict=True):
        all_side = keep & ~in_peak
        exposure = float(np.mean([fractions[name] for name in channel[all_side]]))
        used = keep & ((split == "test") | in_peak)
        counts = np.histogram(masses[used], bins=edges)[0]
        if not (0. < exposure <= 1. and counts[side].sum() and counts[~side].sum()):
            raise ValueError(f"Missing held-out sideband or control peak support for {category}.")
        grouped[category] = (counts, exposure, int(all_side.sum()))
    return grouped, fractions, selection["tight_event_keys_checked"], region


def shared_shape_deviance(control, tight, fixed, basis, side, control_fit, tight_fit, allow_tilt):
    """Compare sideband shapes with separate control and tight normalizations."""
    cp = control_fit[0]
    tp = tight_fit[0]
    initial = [cp[0], tp[0], *cp[1:]]
    tight_columns = [1, *range(2, len(initial))]
    if allow_tilt:
        tight_columns[1] = len(initial)
        initial.append(tp[1])
    control_columns = [0, *range(2, len(cp) + 1)]
    bounds = [CONTINUUM_NORM_BOUND] * 2 + [CONTINUUM_SHAPE_BOUND] * (len(initial) - 2)

    def objective(params):
        half_deviance = 0.
        gradient = np.zeros(len(params))
        for counts, offset, columns in ((control, 0., control_columns), (tight, fixed, tight_columns)):
            mean, jac = continuum(params[columns], basis, side)
            mean = (mean + offset)[side]
            observed = counts[side]
            half_deviance += poisson_half_deviance(observed, mean)
            gradient[columns] += jac[side].T @ (1. - observed / mean)
        return half_deviance, gradient

    fit = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B",
                   options={"ftol": 1e-13, "gtol": 1e-8})
    if not fit.success:
        fit = minimize(objective, fit.x, jac=True, bounds=bounds, method="SLSQP",
                       options={"ftol": 1e-10, "maxiter": 300})
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f"Sideband transfer fit failed: {fit.message}")
    return float(2. * fit.fun)


def peak_statistics(counts, expected):
    total = counts.sum()
    conditional = expected / expected.sum() * total
    return (float(total - expected.sum()),
            float(2. * poisson_half_deviance(counts, conditional)) if total else 0.)


def near_sideband_transfer(observed, tight, fixed, basis, side, edges):
    """Test smooth transfer on both tight sideband bins bordering the peak."""
    adjacent = np.logical_or.reduce([(edges[:-1] >= lo) & (edges[1:] <= hi) for lo, hi in NEAR_SIDEBANDS])
    far = side & ~adjacent
    ct_far = mass.continuum_fit(observed, np.zeros_like(observed), basis, far)
    tt_far = mass.continuum_fit(tight, fixed, basis, far)
    transfer = tt_far[1][adjacent] / ct_far[1][adjacent]
    gradient_tight = tt_far[2][adjacent] * (observed[adjacent] / ct_far[1][adjacent])[:, None]
    gradient_control = -ct_far[2][adjacent] * (transfer * observed[adjacent] / ct_far[1][adjacent])[:, None]
    prediction = transfer * observed[adjacent] + fixed[adjacent]
    covariance = (np.diag(prediction + transfer**2 * ct_far[1][adjacent])
                  + gradient_tight @ tt_far[3] @ gradient_tight.T
                  + gradient_control @ ct_far[3] @ gradient_control.T)
    residual = tight[adjacent] - prediction
    q = float(residual @ np.linalg.solve(covariance, residual))
    return dict(near_sideband_windows_gev=NEAR_SIDEBANDS,
                near_sideband_tight_observed=tight[adjacent].tolist(),
                near_sideband_tight_transferred=prediction.tolist(),
                near_sideband_tight_prediction_and_counting_errors=np.sqrt(np.diag(covariance)).tolist(),
                near_sideband_transfer_pvalue=float(chi2.sf(q, adjacent.sum())))


def check_category(category, observed, fraction, all_side_count, tight, model, index, toys, rng):
    side = model.side
    core = ~side
    span = slice(index * model.bin_count, (index + 1) * model.bin_count)
    params, basis = model.blocks[index]
    shape = model.signal[span] / model.signal[span].sum()
    previous = model.nominal[params]
    other_higgs = model.resonant[span]
    side_higgs = other_higgs + model.signal[span]
    zeros = np.zeros_like(observed)
    ctl = mass.continuum_fit(observed, zeros, basis, side)
    tight_fit = mass.continuum_fit(tight, side_higgs, basis, side)
    nominal_tight, _ = continuum(previous, basis, side)
    np.testing.assert_allclose(tight_fit[1], nominal_tight, atol=1e-6, rtol=1e-6)
    expected = ctl[1] * np.where(side, 1., 1. / fraction)
    shift, shape_q = peak_statistics(observed[core], expected[core])
    gradient = (ctl[2][core] / fraction).sum(axis=0)
    predicted_error = float(np.sqrt(gradient @ ctl[3] @ gradient))

    constant = shared_shape_deviance(observed, tight, side_higgs, basis, side, ctl, tight_fit, False)
    tilted = shared_shape_deviance(observed, tight, side_higgs, basis, side, ctl, tight_fit, True)
    separate = ctl[4] + tight_fit[4]
    df = len(ctl[0]) - 1

    def signal_proxy(control_peak, prediction_peak):
        synthetic = nominal_tight + other_higgs
        synthetic[core] = nominal_tight[core] * control_peak / prediction_peak + other_higgs[core]
        return mass.fit_simulated_signal(synthetic, other_higgs, shape, basis, previous, nominal_tight.sum())

    fitted_bias, _ = signal_proxy(observed[core], expected[core])
    zero, tight_stat = signal_proxy(expected[core], expected[core])
    if abs(zero) > 1e-4:
        raise ValueError("The no-residual control failed signed-signal closure.")
    simulated = rng.poisson(expected, size=(toys, len(expected)))
    closure = np.empty((toys, 3))
    for i, toy in enumerate(simulated):
        toy_fit = mass.continuum_fit(toy, zeros, basis, side)
        toy_expectation = toy_fit[1][core] / fraction
        closure[i, :2] = peak_statistics(toy[core], toy_expectation)
        closure[i, 2] = signal_proxy(toy[core], toy_expectation)[0]

    def empirical_p(value, sample):
        return float((1 + np.count_nonzero(sample >= value)) / (toys + 1))

    bins = [dict(category=category, mass_low_gev=lo, mass_high_gev=hi,
                 region="control_peak" if core[i] else "sideband",
                 control_count=int(observed[i]), control_sideband_fit=float(expected[i]),
                 tight_count=int(tight[i]) if side[i] else None,
                 tight_continuum_sideband_fit=float(nominal_tight[i]))
            for i, (lo, hi) in enumerate(zip(model.edges[:-1], model.edges[1:], strict=True))]
    proxy_error = float(closure[:, 2].std(ddof=1))
    result = dict(
        category=category, control_test_sideband=int(observed[side].sum()), all_control_sideband=all_side_count,
        tight_sideband=int(tight[side].sum()), control_sideband_test_fraction=fraction,
        control_peak_observed=int(observed[core].sum()), control_peak_predicted=float(expected[core].sum()),
        control_peak_prediction_fit_error=predicted_error,
        control_peak_count_pvalue=empirical_p(abs(shift), np.abs(closure[:, 0])),
        control_peak_shape_pvalue=empirical_p(shape_q, closure[:, 1]),
        control_peak_count_difference=shift, tight_peak_continuum=float(nominal_tight[core].sum()),
        sideband_constant_transfer_pvalue=float(chi2.sf(max(0., constant - separate), df)),
        sideband_extra_curvature_pvalue=float(chi2.sf(max(0., tilted - separate), df - 1)) if df > 1 else None,
        proxy_tight_spurious_signal_events=fitted_bias, proxy_tight_control_stat_error_events=proxy_error,
        proxy_tight_stat_scale_events=tight_stat, proxy_tight_bias_over_tight_stat=fitted_bias / tight_stat,
        proxy_tight_control_error_over_tight_stat=proxy_error / tight_stat,
        proxy_tight_spurious_signal_pvalue=empirical_p(abs(fitted_bias), np.abs(closure[:, 2])),
        **near_sideband_transfer(observed, tight, side_higgs, basis, side, model.edges),
    )
    return result, bins


def plot_control(path, rows, results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for category, ax, result in zip(CATEGORIES, axes, results, strict=True):
        bins = [row for row in rows if row["category"] == category]
        lo = np.array([row["mass_low_gev"] for row in bins])
        hi = np.array([row["mass_high_gev"] for row in bins])
        width = hi - lo
        observed = np.array([row["control_count"] for row in bins])
        predicted = np.array([row["control_sideband_fit"] for row in bins])
        exposure = np.where([row["region"] == "sideband" for row in bins],
                            result["control_sideband_test_fraction"], 1.)
        ax.axvspan(*PEAK, color="#e8edf2", label="Control peak window")
        ax.stairs(predicted / (width * exposure), np.r_[lo, hi[-1]], color="#995021", label="Sideband fit")
        ax.errorbar((lo + hi) / 2., observed / (width * exposure), yerr=np.sqrt(observed) / (width * exposure),
                    fmt="o", color="#224c6c", ms=3, label="Disjoint control data")
        ax.set(title=f"{category.capitalize()} BDT score", xlabel=r"$m_{\gamma\gamma}$ [GeV]",
               ylabel="Full-control equivalent events / GeV")
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-features", type=Path, default=Path("data/processed/photon_control_full_mass_features"))
    parser.add_argument("--category-dir", type=Path, default=Path("results/category_optimization"))
    parser.add_argument("--likelihood-dir", type=Path, default=Path("results/likelihood_analysis"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/continuum_extrapolation"))
    parser.add_argument("--toys", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12908)
    args = parser.parse_args()
    if args.toys < 2 or args.seed < 0:
        parser.error("Use at least two toys and a nonnegative seed.")
    output = PROJECT_ROOT / args.output_dir
    try:
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        likelihood = read_json(PROJECT_ROOT / args.likelihood_dir / "likelihood_summary.json")
        if (likelihood["blinded"] is not True or likelihood["subset"]
                or likelihood["inference"] != "expected only"):
            raise ValueError("A complete blinded likelihood bundle is required.")
        mass_dir = PROJECT_ROOT / likelihood["mass_model_dir"]
        config, model = import_module("09_likelihood_analysis").read_mass_model(mass_dir)
        if config["score_threshold"] != likelihood["score_threshold"]:
            raise ValueError("Frozen mass and likelihood category bounds disagree.")
        with (mass_dir / "mass_model_bins.csv").open(newline="", encoding="utf-8") as stream:
            spectra = list(csv.DictReader(stream))
        grouped, fractions, checked, region = read_control(PROJECT_ROOT / args.control_features,
                                                           PROJECT_ROOT / args.category_dir, model.edges,
                                                           model.side, config["score_threshold"])
        rows, results = [], []
        rng = np.random.default_rng(args.seed)
        for i, category in enumerate(CATEGORIES):
            tight = np.array([int(r["tight_count"]) if r["tight_count"] else 0
                              for r in spectra if r["category"] == category])
            result, bins = check_category(category, *grouped[category], tight, model, i, args.toys, rng)
            results.append(result)
            rows.extend(bins)
        summary = dict(
            blinded=True, tight_peak_observations_used=False, peak_window_gev=PEAK, control_region=region,
            control_features=args.control_features.as_posix(), likelihood=args.likelihood_dir.as_posix(),
            category_dir=args.category_dir.as_posix(), score_threshold=config["score_threshold"],
            continuum_families=likelihood["continuum_families"], control_tight_overlap=0,
            tight_keys_checked_for_overlap=checked, control_test_fraction_by_channel=fractions,
            toys=args.toys, seed=args.seed, categories=results,
            transfer_assumption="The separate nominal sideband fits give a smooth gain from the photon "
                                "control to tight continuum. The observed peak residual in the disjoint "
                                "control is transported via this fitted ratio.",
            spurious_signal_scope="Control counting precision at fixed tight continuum, conditional on "
                                  "the transfer; tight peak counts were never read.",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "study"
            stage.mkdir()
            mass.write_csv(stage / "mass_bins.csv", rows)
            plot_control(stage / "control_peak_closure.png", rows, results)
            (stage / "continuum_extrapolation_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            stage.rename(output)
    except (OSError, ValueError, KeyError, AssertionError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Control continuum validation failed: {error}\n")
    for result in results:
        print(f"{result['category']}: control peak observed {result['control_peak_observed']}, "
              f"expected {result['control_peak_predicted']:.2f}, "
              f"p={result['control_peak_count_pvalue']:.3f}")
    print(f"Saved blinded control validation to {output}")


if __name__ == "__main__":
    main()
