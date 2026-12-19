"""Validate the joint BDT C diphoton likelihood while the tight peak stays blinded."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import scipy
from scipy.optimize import brentq, minimize
from scipy.stats import norm

from mass_model_common import (
    CATEGORIES, CONTINUUM_NORM_BOUND, CONTINUUM_SHAPE_BOUND, PEAK, SIDEBANDS,
    continuum, continuum_basis, poisson_half_deviance,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {"low": "exponential_quadratic", "high": "exponential"}


def read_mass_model(directory):
    """Load only the frozen templates and check that the data table is blinded."""
    summary = json.loads((directory / "mass_model_summary.json").read_text(encoding="utf-8"))
    if (summary["blinded"] is not True or summary["model"] != "C"
            or summary["peak_window_gev"] != list(PEAK)
            or [tuple(window) for window in summary["sidebands_gev"]] != list(SIDEBANDS)):
        raise ValueError("Expected blinded BDT C mass-model inputs with the standard sidebands.")
    edges = np.asarray(summary["edges_gev"], dtype=float)
    if (edges.ndim != 1 or not np.isfinite(edges).all() or not (np.diff(edges) > 0.).all()
            or not {105., *PEAK, 160.}.issubset(edges) or (edges[0], edges[-1]) != (105., 160.)):
        raise ValueError("Invalid mass bin edges for the blinded likelihood.")
    side = (edges[1:] <= PEAK[0]) | (edges[:-1] >= PEAK[1])
    with (directory / "mass_model_bins.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(CATEGORIES) * len(side) or {row["category"] for row in rows} != set(CATEGORIES):
        raise ValueError("Expected two complete BDT C mass spectra.")

    signal, resonant, prefit = [], [], []
    for category in CATEGORIES:
        bins = [row for row in rows if row["category"] == category]
        windows = [(float(r["mass_low_gev"]), float(r["mass_high_gev"])) for r in bins]
        if windows != list(zip(edges[:-1], edges[1:], strict=True)):
            raise ValueError(f"Unaligned mass bins in {category}.")
        sideband_count = [0, 0]
        for row, (lo, _), use_side in zip(bins, windows, side, strict=True):
            count = row["tight_count"]
            if ((row["blinded"] != str(not use_side))
                    or (use_side and not count.isdecimal()) or (not use_side and count != "")):
                raise ValueError("Observed data must be integer sideband counts with empty peak cells.")
            if use_side:
                sideband_count[int(lo >= PEAK[1])] += int(count)
        entry = summary["categories"][category]
        if sideband_count != entry["tight_sideband_counts"]:
            raise ValueError(f"Sideband counts disagree with the mass-model summary in {category}.")
        signal.append([float(r["ttH_sm"]) for r in bins])
        resonant.append([float(r["other_higgs_sm"]) for r in bins])
        if category == "low":
            quadratic = next((r for r in entry.get("low_score_shape_comparison", [])
                              if r["continuum"] == FAMILIES[category]), None)
            if quadratic is None:
                raise ValueError("Run script 08's quadratic-exponential sideband study first.")
            parameters = [quadratic[name] for name in
                          ("log_sideband_norm", "scaled_linear_parameter", "scaled_quadratic_parameter")]
            background_column = "continuum_exponential_quadratic"
        else:
            parameters = entry["exponential_log_sideband_norm_and_scaled_slope"]
            background_column = "continuum_exp"
        prefit.append(parameters)
        expected, _ = continuum(np.asarray(parameters), continuum_basis(edges, FAMILIES[category]), side)
        if not np.allclose(expected, [float(r[background_column]) for r in bins], rtol=1e-9, atol=1e-10):
            raise ValueError(f"Saved continuum parameters do not reproduce the {category} template.")
    signal, resonant = np.asarray(signal), np.asarray(resonant)
    if not all(np.all(np.isfinite(x) & (x >= 0.)) for x in (signal, resonant)) or np.any(signal.sum(axis=1) <= 0.):
        raise ValueError("Expected nonnegative finite fitted templates and positive signal yield in each category.")
    return summary, JointLikelihood(edges, side, signal, resonant, prefit)


@dataclass
class FitResult:
    mu: float
    nuisance: np.ndarray
    half_deviance: float


class JointLikelihood:
    def __init__(self, edges, side, signal, resonant, prefit):
        self.edges = edges
        self.side = side
        self.signal = signal.ravel()
        self.resonant = resonant.ravel()
        self.nominal = np.concatenate(prefit)
        self.blocks = []
        self.bounds = []
        offset = 0
        for category, parameters in zip(CATEGORIES, prefit, strict=True):
            basis = continuum_basis(edges, FAMILIES[category])
            count = 1 + basis[0].shape[-1]
            if len(parameters) != count:
                raise ValueError(f"Incorrect number of continuum parameters in {category}.")
            self.blocks.append((slice(offset, offset + count), basis))
            self.bounds.extend([CONTINUUM_NORM_BOUND, *([CONTINUUM_SHAPE_BOUND] * (count - 1))])
            offset += count
        self.bounds = tuple(self.bounds)
        self.bin_count = len(side)

    def prediction(self, nuisance, mu, *, fixed_higgs=None):
        offset = self.resonant if fixed_higgs is None else fixed_higgs
        expected = offset + mu * self.signal
        gradient = np.zeros((len(expected), len(nuisance) + 1))
        gradient[:, -1] = self.signal
        for index, (parameters, basis) in enumerate(self.blocks):
            rows = slice(index * self.bin_count, (index + 1) * self.bin_count)
            background, derivative = continuum(nuisance[parameters], basis, self.side)
            expected[rows] += background
            gradient[rows, parameters] = derivative
        return expected, gradient

    def fit(self, counts, fixed_mu=None, start=None, *, fixed_higgs=None):
        """Fit both categories, with optional fixed signal strength for profiling."""
        counts = np.asarray(counts, dtype=float)
        if counts.shape != self.signal.shape or not np.all(np.isfinite(counts) & (counts >= 0.)):
            raise ValueError("The simulated counts must be finite, nonnegative and match both mass spectra.")
        if fixed_mu is not None and (not np.isfinite(fixed_mu) or fixed_mu < 0.):
            raise ValueError("The physical signal strength must be finite and nonnegative.")
        if fixed_higgs is not None:
            fixed_higgs = np.asarray(fixed_higgs, dtype=float)
            if (fixed_mu != 0. or fixed_higgs.shape != self.signal.shape
                    or not np.all(np.isfinite(fixed_higgs) & (fixed_higgs >= 0.))):
                raise ValueError("A fixed Higgs spectrum requires fixed_mu=0 and nonnegative yields in all bins.")
        nuisance = self.nominal if start is None else start.nuisance
        if fixed_mu is None:
            initial = np.r_[nuisance, 1. if start is None else start.mu]
            bounds = (*self.bounds, (0., None))
        else:
            initial, bounds = nuisance, self.bounds

        def objective(values):
            if fixed_mu is None:
                expected, gradient = self.prediction(values[:-1], values[-1])
            else:
                expected, gradient = self.prediction(values, fixed_mu, fixed_higgs=fixed_higgs)
                gradient = gradient[:, :-1]
            return poisson_half_deviance(counts, expected), gradient.T @ (1. - counts / expected)

        result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 500, "maxls": 50})
        if not result.success:
            result = minimize(objective, result.x, jac=True, method="SLSQP", bounds=bounds,
                              options={"ftol": 1e-11, "maxiter": 500})
        params = result.x[:-1] if fixed_mu is None else result.x
        mu = float(result.x[-1]) if fixed_mu is None else float(fixed_mu)
        interior = all(lo + 1e-5 < p < hi - 1e-5 for p, (lo, hi) in zip(params, self.bounds, strict=True))
        if not result.success or not np.isfinite(result.fun) or not interior:
            raise ValueError(f"Joint simulated fit failed to reach a valid optimum: {result.message}")
        return FitResult(mu, params, float(result.fun))


class Profile:
    def __init__(self, model, counts, best=None):
        self.model = model
        self.counts = counts
        self.best = model.fit(counts) if best is None else best
        self.fits = {self.best.mu: self.best}

    def q(self, mu):
        if mu not in self.fits:
            self.fits[mu] = self.model.fit(self.counts, fixed_mu=mu, start=self.best)
        difference = 2. * (self.fits[mu].half_deviance - self.best.half_deviance)
        if difference < -1e-6:
            raise ValueError("A fixed-signal fit found a better optimum than the free fit.")
        return max(0., difference)

    def discovery(self):
        return self.q(0.) if self.best.mu > 1e-7 else 0.

    def interval(self, cutoff):
        minimum = self.best.mu
        lower = brentq(lambda mu: self.q(mu) - cutoff, 0., minimum) if self.q(0.) > cutoff else 0.
        upper = minimum + 1.
        while self.q(upper) < cutoff:
            upper = minimum + 2. * (upper - minimum)
            if upper > 1e5:
                raise ValueError("Could not bracket the upper endpoint of the likelihood profile.")
        upper = brentq(lambda mu: self.q(mu) - cutoff, minimum, upper)
        return [float(lower), float(upper)]


def asimov_profiles(model):
    counts = {mu: model.prediction(model.nominal, mu)[0] for mu in (0., 1.)}
    profiles = {mu: Profile(model, values) for mu, values in counts.items()}
    for mu, profile in profiles.items():
        if abs(profile.best.mu - mu) > 1e-5 or profile.q(mu) > 1e-8:
            raise ValueError(f"Joint Asimov closure failed for injected mu={mu:g}.")
    return counts, profiles


def poisson_tests(model, counts, n_toys, seed):
    rng = np.random.default_rng(seed)
    rows = []
    distributions = {}
    for mu, expectation in counts.items():
        simulated = rng.poisson(expectation, size=(n_toys, len(expectation)))
        q_values, strengths, covered = [], [], []
        for index, spectrum in enumerate(simulated, start=1):
            profile = Profile(model, spectrum)
            q0 = profile.discovery()
            qt = profile.q(mu) if mu != 0. else q0
            q_values.append(q0)
            strengths.append(profile.best.mu)
            covered.append(qt <= 1.)
            rows.append(dict(injected_mu=mu, toy=index, fitted_mu=profile.best.mu, q0=q0,
                             profile_statistic_at_injected_mu=qt))
        distributions[mu] = (np.array(q_values), np.array(strengths), float(np.mean(covered)))

    null_q, null_mu, _ = distributions[0.]
    signal_q, signal_mu, coverage = distributions[1.]
    median_q = float(np.median(signal_q))
    tail_count = int(np.count_nonzero(null_q >= median_q))
    p = (tail_count + 1) / (n_toys + 1)
    results = dict(
        toys_per_hypothesis=n_toys, seed=seed,
        null_fraction_q0_zero=float(np.mean(null_q == 0.)),
        null_median_fitted_mu=float(np.median(null_mu)),
        sm_fitted_mu_quantiles_16_50_84=np.quantile(signal_mu, [.16, .5, .84]).tolist(),
        sm_68_profile_interval_empirical_coverage=coverage,
        sm_median_q0=median_q, null_tail_exceedances_at_sm_median=tail_count,
        null_tail_probability_at_sm_median=float(p),
        null_tail_probability_counting_error=float(np.sqrt(p * (1. - p) / n_toys)),
        median_expected_significance_toy_calibrated=float(max(0., norm.isf(p))),
    )
    return rows, results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_profiles(stage, profiles, maximum):
    mu_grid = np.linspace(0., maximum, 81)
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
    for injected_mu, profile in profiles.items():
        q = [profile.q(mu) for mu in mu_grid]
        rows.extend(dict(injected_mu=injected_mu, mu=mu, twice_delta_nll=value)
                    for mu, value in zip(mu_grid, q, strict=True))
        ax.plot(mu_grid, q, label=f"Asimov injection $\\mu={injected_mu:g}$")
    for cutoff, label in ((1., "68% profile threshold"), (norm.ppf(.975)**2, "95% profile threshold")):
        ax.axhline(cutoff, linewidth=1., linestyle="--", label=label)
    ax.set(xlabel=r"$\mu_{t\bar{t}H}$", ylabel=r"$2\Delta\mathrm{NLL}$", title="Joint blinded likelihood")
    ax.legend(fontsize=9)
    fig.savefig(stage / "signal_strength_profile.png", dpi=150)
    plt.close(fig)
    write_csv(stage / "profile_scan.csv", rows)


def analyze(stage, model, toys, seed):
    counts, profiles = asimov_profiles(model)
    sm_profile = profiles[1.]
    q0 = sm_profile.discovery()
    confidence_68 = sm_profile.interval(1.)
    cutoff_95 = float(norm.ppf(.975)**2)
    confidence_95 = sm_profile.interval(cutoff_95)
    # For the background-only median, CLs = 2 * (1 - Phi(sqrt(q_mu,A))).
    upper_limit = profiles[0.].interval(cutoff_95)[1]
    write_profiles(stage, profiles, 1.1 * max(confidence_95[1], upper_limit))

    asimov_rows = []
    for index, category in enumerate(CATEGORIES):
        for i, (low, high) in enumerate(zip(model.edges[:-1], model.edges[1:], strict=True)):
            k = index * model.bin_count + i
            asimov_rows.append(dict(category=category, continuum_family=FAMILIES[category],
                                    mass_low_gev=low, mass_high_gev=high,
                                    continuum=counts[0.][k] - model.resonant[k],
                                    other_higgs_sm=model.resonant[k], ttH_sm=model.signal[k],
                                    asimov_mu_0=counts[0.][k], asimov_mu_1=counts[1.][k]))
    write_csv(stage / "asimov_mass_bins.csv", asimov_rows)
    results = dict(
        asimov_recovery={str(int(mu)): profile.best.mu for mu, profile in profiles.items()},
        sm_asimov_q0=q0, median_expected_significance_asymptotic=float(np.sqrt(q0)),
        sm_asimov_mu_profile_68_interval=confidence_68, sm_asimov_mu_profile_95_interval=confidence_95,
        background_asimov_median_expected_cls_95_upper_limit=upper_limit,
    )
    if toys:
        rows, results["poisson_tests"] = poisson_tests(model, counts, toys, seed)
        write_csv(stage / "poisson_tests.csv", rows)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-model-dir", type=Path, default=Path("results/mass_modeling_bias_check"))
    parser.add_argument("--output-dir", type=Path, help="New folder for the expected-only likelihood results.")
    parser.add_argument("--toys-per-hypothesis", type=int, default=1000,
                        help="Poisson spectra each at mu=0 and mu=1 (0 runs Asimov only).")
    parser.add_argument("--seed", type=int, default=9209)
    args = parser.parse_args()
    if args.toys_per_hypothesis < 0 or args.seed < 0:
        parser.error("The number of toys and the seed must be nonnegative.")
    try:
        prefit, model = read_mass_model(PROJECT_ROOT / args.mass_model_dir)
        default = "results/likelihood_analysis_preview" if prefit["subset"] else "results/likelihood_analysis"
        output = PROJECT_ROOT / (args.output_dir or Path(default))
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            summary = dict(
                blinded=True, inference="expected only", model="C", continuum_families=FAMILIES,
                mass_model_dir=args.mass_model_dir.as_posix(), subset=prefit["subset"],
                peak_window_gev=PEAK, sidebands_gev=SIDEBANDS, edges_gev=model.edges.tolist(),
                score_threshold=prefit["score_threshold"], target_luminosity_fb_inverse=prefit["target_luminosity_fb_inverse"],
                scope="Poisson counting statistics with profiled continuum parameters and fixed nominal Higgs templates",
                versions={"python": sys.version.split()[0], "numpy": np.__version__,
                          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                **analyze(stage, model, args.toys_per_hypothesis, args.seed),
            )
            (stage / "likelihood_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Blinded likelihood analysis failed: {error}\n")
    print(f"Expected significance: {summary['median_expected_significance_asymptotic']:.3f} sigma")
    print(f"SM Asimov 68% profile interval: {summary['sm_asimov_mu_profile_68_interval']}")
    print(f"Saved expected-only results to {output}")


if __name__ == "__main__":
    main()
