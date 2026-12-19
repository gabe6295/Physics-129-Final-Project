"""Build blinded diphoton mass models for the two BDT C categories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from scipy.optimize import least_squares, minimize
from scipy.special import ndtr
from scipy.stats import chi2

from mass_model_common import (
    CATEGORIES, CONTINUUM_NORM_BOUND, CONTINUUM_SHAPE_BOUND, PEAK, PIVOT, SCALE,
    SIDEBANDS, continuum, continuum_basis, poisson_half_deviance,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ("hadronic", "leptonic")
LOW_SCORE_MODELS = ("exponential", "power_law", "exponential_quadratic")


def mass_edges(sideband_width, peak_width):
    parts = []
    for lo, hi, width in ((105., 120., sideband_width), (*PEAK, peak_width),
                          (130., 160., sideband_width)):
        intervals = round((hi - lo) / width)
        if intervals < 1 or not np.isclose(intervals * width, hi - lo, rtol=0., atol=1e-8):
            raise ValueError("Bin widths must divide their mass intervals exactly.")
        parts.append(np.linspace(lo, hi, intervals + 1)[:-1])
    edges = np.r_[*parts, 160.]
    core = (edges[:-1] >= PEAK[0]) & (edges[1:] <= PEAK[1])
    if core.sum() < 5:
        raise ValueError("Use at least five peak bins for the signed-MC Gaussian fits.")
    return edges, core


def read_blinded(directory):
    summary = json.loads((directory / "category_summary.json").read_text(encoding="utf-8"))
    if summary["baseline"] != "C" or summary["peak_window_gev"] != list(PEAK):
        raise ValueError("Expected the BDT C baseline and the [120, 130) GeV blinded window.")
    if [tuple(row[1:]) for row in summary["sidebands_gev"]] != list(SIDEBANDS):
        raise ValueError("Unexpected tight sideband definitions in the category bundle.")
    training_dir = PROJECT_ROOT / summary["bdt_dir"]
    training = json.loads((training_dir / "training_summary.json").read_text(encoding="utf-8"))
    if training["target_luminosity_fb_inverse"] != summary["target_luminosity_fb_inverse"]:
        raise ValueError("The category and training luminosities differ.")

    columns = ("sample_group", "dataset", "split", "process", "selection_channel", "m_yy",
               "weight_base", "score_C", "category_C", "runNumber", "eventNumber", "dsid")
    filters = [[("sample_group", "=", "nominal-mc"), ("dataset", "in", ["ttH", "other_higgs"])]]
    filters += [[("sample_group", "=", "data"), ("dataset", "=", "tight_sideband"),
                 ("m_yy", ">=", lo), ("m_yy", "<", hi)] for lo, hi in SIDEBANDS]
    # Do not return any observed event inside the blinded interval from the input read.
    events = pq.read_table(directory / "category_assignments.parquet", columns=list(columns), filters=filters)
    data = {name: events[name].to_numpy() for name in columns}
    mass, dataset = data["m_yy"], data["dataset"]
    tight = dataset == "tight_sideband"
    band_counts = [int((tight & (lo <= mass) & (mass < hi)).sum()) for lo, hi in SIDEBANDS]
    if band_counts != summary["tight_sideband_counts"] or sum(band_counts) != tight.sum():
        raise ValueError("Observed rows disagree with the blinded tight-sideband census.")
    threshold = summary["models"]["C"]["threshold"]
    scores = data["score_C"]
    if not (
        np.all(np.isfinite(mass) & (105. <= mass) & (mass < 160.))
        and np.isfinite(data["weight_base"]).all()
        and np.all(data["weight_base"][tight] == 1.)
        and np.all(np.isfinite(scores) & (0 <= scores) & (scores <= 1))
        and np.array_equal(data["category_C"], np.where(scores >= threshold, "high", "low"))
    ):
        raise ValueError("Invalid mass, weight, score or saved category in the assignment table.")
    keys = list(zip(np.where(tight, "data", "mc"), np.where(tight, data["runNumber"], data["dsid"]),
                    data["eventNumber"], strict=True))
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated physical event identities in the blinded mass input.")

    scales = {}
    for split in ("test", "validation"):
        weights = data["weight_base"].copy()
        scales[split] = {}
        for channel in CHANNELS:
            mask = (dataset == "ttH") & (data["split"] == split) & (data["selection_channel"] == channel)
            key = f"ttH/{channel}"
            expected = training["split_counts"][split][key]
            if int(mask.sum()) != expected:
                raise ValueError(f"Missing or extra {split} ttH rows for {channel}.")
            total = sum(split_counts[key] for split_counts in training["split_counts"].values())
            if total:
                if not expected:
                    raise ValueError(f"No {split} template events in the {channel} signal stratum.")
                scales[split][channel] = total / expected
                weights[mask] *= scales[split][channel]
        data[f"ttH_{split}_weight"] = weights
    return data, summary, scales


def signed_histogram(mass, weight, edges):
    return (np.histogram(mass, bins=edges)[0],
            np.histogram(mass, bins=edges, weights=weight)[0],
            np.histogram(mass, bins=edges, weights=np.square(weight))[0])


def gaussian_bins(edges, mean, sigma):
    # Use the survival-function form on the upper tail to retain tiny bin probabilities.
    a, b = (edges[:-1] - mean) / sigma, (edges[1:] - mean) / sigma
    integrals = np.where(a >= 0., ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))
    return integrals / integrals.sum()


def fit_gaussian(histogram, edges, core):
    """Fit the core with signed bin sums and sumw2, with a fixed signed full-range yield."""
    entries, signed, sumw2 = histogram
    occupied = core & (sumw2 > 0.)
    total, core_yield = float(signed.sum()), float(signed[core].sum())
    if total <= 0. or core_yield <= 0. or occupied.sum() < 4:
        raise ValueError("Insufficient positive signed yield or populated bins for an MC shape fit.")
    error = np.sqrt(sumw2[occupied])

    def residual(parameters):
        probabilities = gaussian_bins(edges, *parameters)
        expected = core_yield * probabilities[occupied] / probabilities[core].sum()
        return (expected - signed[occupied]) / error

    result = least_squares(residual, [PIVOT, 1.6], bounds=([120., .25], [130., 5.]),
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not result.success or np.any(result.active_mask):
        raise ValueError("The signed-MC Gaussian fit did not converge to an interior solution.")
    probabilities = gaussian_bins(edges, *result.x)
    parameters = dict(mean_gev=float(result.x[0]), sigma_gev=float(result.x[1]),
                      core_chi2=float(2 * result.cost), occupied_core_bins=int(occupied.sum()),
                      mc_entries=int(entries.sum()), signed_yield=total, sumw2=float(sumw2.sum()),
                      effective_mc_entries=total**2 / float(sumw2.sum()),
                      mc_sideband_yield=float(signed[~core].sum()),
                      template_sideband_yield=float(total * probabilities[~core].sum()))
    return probabilities, parameters


def higgs_templates(data, category, edges, core):
    region = data["category_C"] == category
    signal = region & (data["dataset"] == "ttH")
    resonant = region & (data["dataset"] == "other_higgs")
    mass = data["m_yy"]
    mc = {}
    for split in ("test", "validation"):
        take = signal & (data["split"] == split)
        mc[f"ttH_{split}"] = signed_histogram(mass[take], data[f"ttH_{split}_weight"][take], edges)
    mc["other_higgs"] = signed_histogram(mass[resonant], data["weight_base"][resonant], edges)
    fits = {name: fit_gaussian(hist, edges, core) for name, hist in mc.items()}
    shapes = {name: fit[0] for name, fit in fits.items()}
    details = {name: fit[1] for name, fit in fits.items()}
    templates = {"ttH_test": details["ttH_test"]["signed_yield"] * shapes["ttH_test"],
                 "ttH_validation": details["ttH_validation"]["signed_yield"] * shapes["ttH_validation"]}
    processes = sorted(set(data["process"][data["dataset"] == "other_higgs"]))
    for process in processes:
        take = resonant & (data["process"] == process)
        mc[process] = signed_histogram(mass[take], data["weight_base"][take], edges)
        total = float(mc[process][1].sum())
        if total < 0.:
            raise ValueError(f"Negative signed full-range yield for {process} / {category}.")
        templates[process] = total * shapes["other_higgs"]
    templates["other_higgs"] = np.sum([templates[p] for p in processes], axis=0)
    return templates, mc, details, processes


def continuum_fit(observed, fixed, basis, mask):
    n = observed[mask]

    def objective(parameters):
        background, jacobian = continuum(parameters, basis, mask)
        expected = (background + fixed)[mask]
        return poisson_half_deviance(n, expected), jacobian[mask].T @ (1. - n / expected)

    n_shape = basis[0].shape[-1]
    initial = np.zeros(1 + n_shape)
    initial[:2] = [np.log(max(1., n.sum() - fixed[mask].sum())), -.5]
    bounds = (CONTINUUM_NORM_BOUND,) + (CONTINUUM_SHAPE_BOUND,) * n_shape
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=bounds, options={"ftol": 1e-13, "gtol": 1e-8})
    if not result.success:
        result = minimize(objective, result.x, jac=True, method="SLSQP",
                          bounds=bounds, options={"ftol": 1e-10, "maxiter": 300})
    internal = all(lo + 1e-3 < x < hi - 1e-3 for x, (lo, hi) in zip(result.x, bounds, strict=True))
    if not result.success or not internal:
        raise ValueError(f"Continuum fit failed to find an interior solution: {result.message}")
    b, jacobian = continuum(result.x, basis, mask)
    information = jacobian[mask].T @ (jacobian[mask] / (b + fixed)[mask, None])
    covariance = np.linalg.inv(information)
    return result.x, b, jacobian, covariance, float(2 * result.fun)


def fit_simulated_signal(observed, resonant, shape, basis, sideband_parameters,
                         continuum_total, initial_yield=0.):
    """Fit a signed yield to a manufactured spectrum with a profiled continuum."""
    use_all = np.ones(len(observed), dtype=bool)
    initial_background = np.r_[np.log(continuum_total), sideband_parameters[1:]]
    starting_counts = continuum(initial_background, basis, use_all)[0] + resonant
    # Scale the optimizer's signal coordinate to the fixed-background counting precision.
    yield_scale = 1. / np.sqrt(np.sum(shape**2 / starting_counts))
    scaled_shape = shape * yield_scale

    def prediction(parameters):
        background, jacobian = continuum(parameters[:-1], basis, use_all)
        expected = background + resonant + parameters[-1] * scaled_shape
        return expected, np.column_stack((jacobian, scaled_shape))

    def objective(parameters):
        expected, jacobian = prediction(parameters)
        expected = np.maximum(1e-10, expected)
        return poisson_half_deviance(observed, expected), jacobian.T @ (1. - observed / expected)

    initial = np.r_[initial_background, initial_yield / yield_scale]
    bounds = (CONTINUUM_NORM_BOUND,) + (CONTINUUM_SHAPE_BOUND,) * (len(initial) - 2) + ((None, None),)
    # Positive Poisson expectations are required even for a negative fitted signal yield.
    constraints = [{"type": "ineq", "fun": lambda p: prediction(p)[0] - 1e-10,
                    "jac": lambda p: prediction(p)[1]}]
    result = minimize(objective, initial, jac=True, method="SLSQP", options={"ftol": 1e-10, "maxiter": 500},
                      bounds=bounds, constraints=constraints)
    expected, jacobian = prediction(result.x)
    if not result.success or np.any(expected <= 0.):
        raise ValueError(f"Simulated signal-yield fit failed: {result.message}")
    information = jacobian.T @ (jacobian / expected[:, None])
    covariance = np.linalg.inv(information)
    statistical_error = float(yield_scale * np.sqrt(covariance[-1, -1]))
    if not np.isfinite(statistical_error) or statistical_error <= 0.:
        raise ValueError("Invalid statistical error on the simulated signal yield.")
    return float(result.x[-1] * yield_scale), statistical_error


def compare_low_score_shapes(shape, resonant, signal_yield, models, core, n_toys, seed):
    """Compare all truth/fit pairs on peak predictions made from blinded sidebands."""
    comparisons, bias_tests = [], []
    rng = np.random.default_rng(seed)
    for family, (params, expected, jacobian, covariance, deviance, _) in models.items():
        peak_gradient = jacobian[core].sum(axis=0)
        ndf = int((~core).sum()) - len(params)
        comparisons.append(dict(
            continuum=family, sideband_deviance=deviance, sideband_ndf=ndf,
            approx_sideband_gof_pvalue=float(chi2.sf(deviance, ndf)) if ndf > 0 else None,
            continuum_peak_yield=float(expected[core].sum()),
            continuum_peak_stat_error=float(np.sqrt(peak_gradient @ covariance @ peak_gradient)),
            log_sideband_norm=float(params[0]), scaled_linear_parameter=float(params[1]),
            scaled_quadratic_parameter=float(params[2]) if len(params) == 3 else None,
        ))
    for truth, (_, background, _, _, _, _) in models.items():
        background_toys = rng.poisson(background + resonant, size=(n_toys, len(background)))
        injected_toys = background_toys + rng.poisson(signal_yield * shape, size=background_toys.shape)
        background_fits = {}
        for scenario, injected, toys in (("background_only", 0., background_toys),
                                         ("sm_signal_injection", signal_yield, injected_toys)):
            expected = background + resonant + injected * shape
            for fit_family, (params, start, _, _, _, basis) in models.items():
                fit_args = (resonant, shape, basis, params, start.sum())
                fitted, stat = fit_simulated_signal(expected, *fit_args)
                bias = fitted - injected
                if truth == fit_family and abs(bias) > 1e-3:
                    raise ValueError(f"Matching-model Asimov recovery failed for {truth} / {scenario}.")
                toy_yields = np.array([fit_simulated_signal(counts, *fit_args, initial_yield=fitted)[0]
                                       for counts in toys])
                toy_bias = float(toy_yields.mean() - injected) if n_toys else None
                toy_sd = float(toy_yields.std(ddof=1)) if n_toys > 1 else None
                paired = None
                if scenario == "background_only":
                    background_fits[fit_family] = toy_yields
                else:
                    paired = toy_yields - background_fits[fit_family]
                bias_tests.append(dict(
                    scenario=scenario, truth_continuum=truth, fit_continuum=fit_family,
                    injected_signal_events=injected, asimov_fitted_signal_events=fitted,
                    asimov_bias_events=bias, asimov_profiled_stat_error_events=stat,
                    asimov_bias_over_stat=bias / stat, poisson_toys=n_toys, toy_mean_bias_events=toy_bias,
                    toy_signal_sd_events=toy_sd, toy_bias_mean_error_events=toy_sd / np.sqrt(n_toys)
                    if toy_sd is not None else None, toy_mean_bias_over_asimov_stat=toy_bias / stat
                    if toy_bias is not None else None,
                    paired_toy_signal_response_events=float(paired.mean())
                    if paired is not None and n_toys else None,
                    paired_response_mean_error_events=float(paired.std(ddof=1) / np.sqrt(n_toys))
                    if paired is not None and n_toys > 1 else None,
                ))
    return comparisons, bias_tests


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(stage, category, edges, core, observed, background, error, alternate, quadratic, templates, mc):
    widths = np.diff(edges)
    centers = edges[:-1] + widths / 2
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    # Only sideband counts are plotted. Lines in the shaded interval are model expectations.
    ax.axvspan(*PEAK, color="0.92", label="Blinded")
    ax.errorbar(centers[~core], observed[~core] / widths[~core],
                yerr=np.sqrt(observed[~core]) / widths[~core], fmt="ko", ms=4, label="Tight sideband data")
    ax.stairs(background / widths, edges, color="#23689b", label="Exponential continuum")
    ax.fill_between(edges, np.r_[(background - error) / widths, ((background - error) / widths)[-1]],
                    np.r_[(background + error) / widths, ((background + error) / widths)[-1]],
                    step="post", color="#23689b", alpha=.2, label="Continuum fit uncertainty")
    ax.stairs(alternate / widths, edges, color="#ae5432", linestyle="--", label="Power-law continuum")
    if quadratic is not None:
        ax.stairs(quadratic / widths, edges, color="#7a5195", linestyle=":", label="Quadratic exponential")
    ax.stairs((background + templates["ttH_test"] + templates["other_higgs"]) / widths, edges,
              color="#215c42", label="Total SM expectation")
    ax.set(xlabel="Diphoton mass [GeV]", ylabel="Events / GeV", title=f"BDT C {category} score")
    ax.legend(fontsize=8)
    fig.savefig(stage / f"mass_model_{category}.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name, label in zip(axes, ("ttH_test", "other_higgs"), ("Held-out ttH", "Other Higgs"), strict=True):
        _, signed, sumw2 = mc[name]
        ax.errorbar(centers[core], signed[core] / widths[core],
                    yerr=np.sqrt(sumw2[core]) / widths[core], fmt="ko", ms=3, label="Signed MC")
        ax.stairs(templates[name] / widths, edges, color="#23689b", label="Gaussian template")
        if name == "ttH_test":
            check = templates["ttH_validation"] * templates[name].sum() / templates["ttH_validation"].sum()
            ax.stairs(check / widths, edges, linestyle="--", color="#ae5432", label="Validation shape")
        ax.set(xlim=PEAK, xlabel="Diphoton mass [GeV]", ylabel="Expected events / GeV", title=label)
        ax.legend(fontsize=8)
    fig.savefig(stage / f"higgs_templates_{category}.png", dpi=150)
    plt.close(fig)


def analyze(stage, data, edges, core, n_toys, seed):
    bins, mc_rows, fits = [], [], {}
    side = ~core
    exp_basis, power_basis, quadratic_basis = (continuum_basis(edges, family) for family in LOW_SCORE_MODELS)
    windows = list(zip(edges[:-1], edges[1:], strict=True))
    for category in CATEGORIES:
        selected = (data["dataset"] == "tight_sideband") & (data["category_C"] == category)
        observed = np.histogram(data["m_yy"][selected], bins=edges)[0]
        if np.any(observed[core]) or any(not np.any(observed[(edges[:-1] >= lo) & (edges[1:] <= hi)])
                                        for lo, hi in SIDEBANDS):
            raise ValueError("Expected only tight sideband data, with support on both sides of the peak.")
        templates, mc, detail, processes = higgs_templates(data, category, edges, core)
        signal, resonant = templates["ttH_test"], templates["other_higgs"]
        parameters, b, jacobian, covariance, deviance = continuum_fit(observed, resonant + signal, exp_basis, side)
        p_parameters, alternative, p_jacobian, p_covariance, p_deviance = continuum_fit(
            observed, resonant + signal, power_basis, side
        )
        _, b_no_signal, _, _, _ = continuum_fit(observed, resonant, exp_basis, side)
        errors = np.sqrt(np.einsum("ni,ij,nj->n", jacobian, covariance, jacobian))
        peak_gradient = jacobian[core].sum(axis=0)
        peak_error = float(np.sqrt(peak_gradient @ covariance @ peak_gradient))

        full_signal = float(signal.sum())
        shape = signal / full_signal
        quadratic = None
        if category == "low":
            quadratic_fit = continuum_fit(observed, resonant + signal, quadratic_basis, side)
            quadratic = quadratic_fit[1]
            models = {
                "exponential": (parameters, b, jacobian, covariance, deviance, exp_basis),
                "power_law": (p_parameters, alternative, p_jacobian, p_covariance, p_deviance, power_basis),
                "exponential_quadratic": (*quadratic_fit, quadratic_basis),
            }
            comparisons, bias_tests = compare_low_score_shapes(shape, resonant, full_signal, models, core, n_toys, seed)
            write_csv(stage / "continuum_shape_comparison.csv", comparisons)
            write_csv(stage / "continuum_bias_tests.csv", bias_tests)
            exponential_tests = {(row["truth_continuum"], row["scenario"]): row["asimov_fitted_signal_events"]
                                 for row in bias_tests if row["fit_continuum"] == "exponential"}
            recovered = exponential_tests["exponential", "sm_signal_injection"]
            null = exponential_tests["exponential", "background_only"]
            fake = exponential_tests["power_law", "background_only"]
        else:
            fit_args = (resonant, shape, exp_basis, parameters, b.sum())
            recovered = fit_simulated_signal(b + resonant + signal, *fit_args)[0]
            null = fit_simulated_signal(b + resonant, *fit_args)[0]
            fake = fit_simulated_signal(alternative + resonant, *fit_args)[0]
            if not (abs(recovered - full_signal) < 1e-3 and abs(null) < 1e-3):
                raise ValueError(f"Exponential Asimov closure failed in category {category}.")

        fits[category] = dict(
            tight_sideband_counts=[int(observed[(edges[:-1] >= lo) & (edges[1:] <= hi)].sum())
                                   for lo, hi in SIDEBANDS],
            background_sidebands=float(b[side].sum()), exponential_slope_per_gev=float(parameters[1] / SCALE),
            exponential_log_sideband_norm_and_scaled_slope=parameters.tolist(),
            exponential_parameter_covariance=covariance.tolist(), exponential_sideband_deviance=deviance,
            exponential_sideband_ndf=int(side.sum()) - 2,
            exponential_peak_yield=float(b[core].sum()), exponential_peak_fit_error=peak_error,
            power_law_index=float(p_parameters[1] * PIVOT / SCALE), power_law_sideband_deviance=p_deviance,
            power_law_peak_yield=float(alternative[core].sum()),
            exponential_peak_yield_with_zero_ttH_in_sideband=float(b_no_signal[core].sum()),
            peak_ttH=float(signal[core].sum()), peak_other_higgs=float(resonant[core].sum()),
            asimov_injected_ttH_yield=full_signal, asimov_recovered_ttH_yield=recovered,
            asimov_exponential_null_ttH_yield=null, asimov_power_law_spurious_ttH_yield=fake,
            higgs_shape_fits=detail,
        )
        if quadratic is not None:
            fits[category]["low_score_shape_comparison"] = comparisons
            fits[category]["low_score_bias_table"] = "continuum_bias_tests.csv"
        print(f"{category}: {observed.sum()} sideband events, extrapolated continuum "
              f"{b[core].sum():.2f} +/- {peak_error:.2f} in the blinded window")
        for i, (lo, hi) in enumerate(windows):
            bins.append(dict(category=category, mass_low_gev=lo, mass_high_gev=hi, blinded=bool(core[i]),
                             tight_count=None if core[i] else int(observed[i]), continuum_exp=b[i],
                             continuum_exp_fit_error=errors[i], continuum_power_law=alternative[i],
                             continuum_exponential_quadratic=quadratic[i] if quadratic is not None else None,
                             ttH_sm=signal[i], other_higgs_sm=resonant[i],
                             total_sm_exp=b[i] + signal[i] + resonant[i]))
            for process in ("ttH_test", "ttH_validation", "other_higgs", *processes):
                raw_count, signed, sumw2 = mc[process]
                mc_rows.append(dict(category=category, process=process, mass_low_gev=lo, mass_high_gev=hi,
                                    mc_entries=int(raw_count[i]), mc_sumw=signed[i], mc_sumw2=sumw2[i],
                                    template_yield=templates[process][i]))
        plots(stage, category, edges, core, observed, b, errors, alternative, quadratic, templates, mc)
    write_csv(stage / "mass_model_bins.csv", bins)
    write_csv(stage / "higgs_templates.csv", mc_rows)
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category-dir", type=Path, default=Path("results/category_optimization"))
    parser.add_argument("--output-dir", type=Path, help="New directory for the blinded mass-model outputs.")
    parser.add_argument("--sideband-bin-width", type=float, default=5.)
    parser.add_argument("--peak-bin-width", type=float, default=1.)
    parser.add_argument("--bias-toys", type=int, default=250,
                        help="Low-score Poisson spectra per truth shape and injection (0 runs Asimov only).")
    parser.add_argument("--bias-seed", type=int, default=8208, help="Seed for the low-score Poisson spectra.")
    args = parser.parse_args()
    if not all(np.isfinite(width) and width > 0. for width in (args.sideband_bin_width, args.peak_bin_width)):
        parser.error("Bin widths must be positive and finite.")
    if args.bias_toys < 0 or args.bias_seed < 0:
        parser.error("The number of bias toys and the seed must be nonnegative.")
    try:
        edges, core = mass_edges(args.sideband_bin_width, args.peak_bin_width)
        data, categories, scales = read_blinded(PROJECT_ROOT / args.category_dir)
        default = "results/mass_modeling_preview" if categories["subset"] else "results/mass_modeling"
        output = PROJECT_ROOT / (args.output_dir or Path(default))
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            summary = dict(
                blinded=True, peak_window_gev=PEAK, sidebands_gev=SIDEBANDS, edges_gev=edges.tolist(),
                subset=categories["subset"], category_dir=args.category_dir.as_posix(), model="C",
                score_threshold=categories["models"]["C"]["threshold"],
                target_luminosity_fb_inverse=categories["target_luminosity_fb_inverse"],
                ttH_split_scales=scales, categories=analyze(stage, data, edges, core, args.bias_toys, args.bias_seed),
                sideband_fit_higgs_offsets="Nominal other Higgs and SM ttH Gaussian tails",
                sm_template_normalization="Signed full-range yield, with Gaussian shape fitted in the MC core",
                continuum_bias_scope="Analytic continuum hypotheses fitted to sidebands; no empirical full-range template",
                bias_toys_per_truth_and_injection=args.bias_toys, bias_toy_seed=args.bias_seed,
                bias_stat_error="Local Poisson Fisher standard error of the signal yield after profiling continuum parameters",
                versions={"python": sys.version.split()[0], "numpy": np.__version__, "pyarrow": pa.__version__,
                          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
            )
            (stage / "mass_model_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Blinded mass modeling failed: {error}\n")
    print(f"Saved the blinded mass model to {output}")


if __name__ == "__main__":
    main()
