"""Profile supported uncertainties and check coverage with blinded Poisson toys."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import scipy
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import ndtr
from scipy.stats import binomtest, norm

from mass_model_common import CATEGORIES, poisson_half_deviance

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LUMINOSITY_SOURCE = "https://arxiv.org/pdf/1802.04146#page=24"
BRANCHING_SOURCE = "https://arxiv.org/pdf/1802.04146#page=4"
PRODUCTION_SOURCE = "https://cds.cern.ch/record/2894897/files/ANA-HIGG-2023-11-PAPER.pdf#page=5"
# ATLAS 13 TeV inclusive cross sections and the larger quoted absolute error, in pb.
PRODUCTION_ERRORS = {
    "ttH": (("ttH",), .51, .05),
    "tH": (("tHjb", "tWH"), .092, .011),
    "ggH": (("ggH",), 48.5, 3.6),
    "VBF": (("VBF",), 3.78, .08),
    "WH": (("W+H", "W-H"), 1.37, .03),
    "ZH": (("ZH",), .76, .02),
    "ggZH": (("ggZH",), .12, .03),
}
CUTOFFS = {"68": 1., "95": float(norm.ppf(.975)**2)}
COVERAGE_POINTS = (("mu_ttH", 0.), ("mu_ttH", 1.), ("kappa_t", 1.), ("kappa_t", -1.))
KAPPA_CALIBRATION_POINTS = (-3., -1.4, -1., -.75, -.3, 0., .45, 1., 2.5, 3.8, 5.65, 6.2, 6.6, 6.95, 7.8)
KAPPA_VALIDATION_POINTS = (-2., -1.2, -1., -.55, 0., .7, 1., 2.8, 3.95, 5.4, 5.95, 6.75, 7.2)
CONTROL_BIAS_EVENTS = {"low": 14., "high": 1.75}
CONTROL_BIAS_SOURCE = "results/continuum_extrapolation/blinded_continuum_sensitivity.json (one-tight control, rounded upward)"
NUISANCE_BOUND = 40.  # Protect numerical evaluation far outside the expected intervals.
OPEN_ITEMS = (
    "Analysis-specific detector efficiency and migration variations for photons, jets, leptons and b-tags; trigger and pile-up calibration.",
    "Validated generator, shower, PDF and scale effects on acceptance and category migration; the inclusive rate priors do not cover those effects.",
    "Resonant-background mass-shape variations and coupling-dependent acceptances, especially for the single-top Higgs modes.",
    "A more precise, nonnegative diphoton-width parameterization near the rounded-model cancellation, and validated parameter correlations.",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(likelihood_dir, coupling_dir, coupling):
    config, model, components, counts = coupling.read_inputs(likelihood_dir)
    scan = json.loads((coupling_dir / "coupling_summary.json").read_text(encoding="utf-8"))
    if (scan["blinded"] is not True or scan["inference"] != "expected only"
            or (PROJECT_ROOT / scan["likelihood_dir"]).resolve() != likelihood_dir.resolve()
            or scan["score_threshold"] != config["score_threshold"]
            or scan["continuum_families"] != config["continuum_families"]):
        raise ValueError("Expected consistent blinded signal-strength and coupling bundles.")
    sm_profile = config["sm_asimov_mu_profile_68_interval"]
    if not (sm_profile[0] < 1. < sm_profile[1]):
        raise ValueError("The script 09 SM interval failed its expected closure check.")
    mass_dir = PROJECT_ROOT / config["mass_model_dir"]
    mass_summary = json.loads((mass_dir / "mass_model_summary.json").read_text(encoding="utf-8"))
    if mass_summary["target_luminosity_fb_inverse"] != 36.1:
        raise ValueError("The source for the integrated luminosity uncertainty applies to 36.1 fb^-1.")
    return config, scan, model, components, counts, mass_dir, mass_summary


def nuisance_inputs(model, nominal, modes, directory, mass_summary, continuum_bias):
    """Build a rate response matrix and a record of each nuisance and its source."""
    records, effects = [], []

    def record(name, group, category, processes, source, **values):
        row = dict(nuisance=name, group=group, category=category, processes=processes, source=source,
                   relative_up_1sigma=None, effective_mc_entries=None, mean_shift_gev=None,
                   nominal_width_gev=None, variation_width_gev=None, spurious_yield_1sigma=None)
        row.update(values)
        records.append(row)

    def rate(name, group, categories, processes, relative, source, effective=None):
        mask = np.isin(CATEGORIES, categories)[:, None] & np.isin(modes, processes)[None, :]
        effects.append(mask * np.log1p(relative))
        record(name, group, "/".join(categories), "/".join(processes), source,
               relative_up_1sigma=relative, effective_mc_entries=effective)

    rate("luminosity", "luminosity", CATEGORIES, modes, .032, LUMINOSITY_SOURCE)
    rate("diphoton_branching_fraction", "inclusive_theory", CATEGORIES, modes, .07 / 2.27, BRANCHING_SOURCE)
    for name, (processes, cross_section, error) in PRODUCTION_ERRORS.items():
        rate(f"inclusive_{name}_rate", "inclusive_theory", CATEGORIES, processes,
             error / cross_section, PRODUCTION_SOURCE)

    table = read_csv(directory / "higgs_templates.csv")
    for c, category in enumerate(CATEGORIES):
        for p, mode in enumerate(modes):
            source = "ttH_test" if mode == "ttH" else mode
            rows = [r for r in table if (r["category"], r["process"]) == (category, source)]
            if len(rows) != model.bin_count:
                raise ValueError(f"Incomplete signed MC moments for {category} / {mode}.")
            signed = sum(float(row["mc_sumw"]) for row in rows)
            squared = sum(float(row["mc_sumw2"]) for row in rows)
            if (not np.isclose(signed, nominal[c, p].sum(), rtol=1e-10, atol=1e-12)
                    or not np.isfinite(squared) or squared < 0.):
                raise ValueError(f"Invalid signed MC moments for {category} / {mode}.")
            if signed == 0. and squared == 0.:
                continue
            if signed <= 0. or squared <= 0.:
                raise ValueError(f"Cannot assign a multiplicative finite-MC uncertainty to {category} / {mode}.")
            rate(f"finite_mc_{category}_{mode}", "finite_mc", (category,), (mode,),
                 np.sqrt(squared) / signed, "Script 08 signed-MC sumw and sumw2", signed**2 / squared)

    shapes = []
    for category in CATEGORIES:
        fits = mass_summary["categories"][category]["higgs_shape_fits"]
        test, validation = fits["ttH_test"], fits["ttH_validation"]
        shift = validation["mean_gev"] - test["mean_gev"]
        shapes.append((test["mean_gev"], test["sigma_gev"], shift,
                       np.log(validation["sigma_gev"] / test["sigma_gev"])))
        record(f"signal_template_{category}", "signal_template", category, "ttH",
               "Script 08 held-out versus validation MC Gaussian shape spread",
               mean_shift_gev=shift, nominal_width_gev=test["sigma_gev"],
               variation_width_gev=validation["sigma_gev"])

    if continuum_bias == "control":
        bias = CONTROL_BIAS_EVENTS
        source = CONTROL_BIAS_SOURCE
    elif continuum_bias == "analytic":
        bias_rows = read_csv(directory / "continuum_bias_tests.csv")
        low = {row["truth_continuum"]: abs(float(row["asimov_bias_events"])) for row in bias_rows
               if row["scenario"] == "background_only" and row["fit_continuum"] == "exponential_quadratic"}
        if set(low) != {"exponential", "power_law", "exponential_quadratic"}:
            raise ValueError("Missing the script 08 low-score continuum bias comparisons.")
        bias = {"low": max(low.values()),
                "high": abs(mass_summary["categories"]["high"]["asimov_power_law_spurious_ttH_yield"])}
        source = "Script 08 maximum tested absolute background-only Asimov bias for the nominal family"
    else:
        raise ValueError(f"Unknown continuum bias model: {continuum_bias}")
    for category in CATEGORIES:
        record(f"continuum_bias_{category}", "continuum_bias", category, "continuum",
               source, spurious_yield_1sigma=bias[category])
    return np.stack(effects, axis=-1), shapes, np.asarray([bias[name] for name in CATEGORIES]), records


def gaussian_morph(edges, nominal, nuisance):
    """Return normalized Gaussian bin probabilities and their nuisance derivative."""
    mean, sigma, delta_mean, delta_log_sigma = nominal
    mean += nuisance * delta_mean
    sigma *= np.exp(nuisance * delta_log_sigma)
    z = (edges - mean) / sigma
    a, b = z[:-1], z[1:]
    integrals = np.where(a >= 0., ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))
    cdf_derivative = np.exp(-.5 * z**2) / np.sqrt(2. * np.pi) * (-delta_mean / sigma - z * delta_log_sigma)
    derivative = np.diff(cdf_derivative)
    probabilities = integrals / integrals.sum()
    return probabilities, (derivative - probabilities * derivative.sum()) / integrals.sum()


class SystematicLikelihood:
    def __init__(self, model, components, counts, modes, directory, summary, *, continuum_bias="control",
                 jer_up_ratios=None):
        self.model = model
        self.counts = counts
        self.nominal = components.T.reshape(len(CATEGORIES), model.bin_count, len(modes)).transpose(0, 2, 1)
        self.rate, self.shapes, bias, self.records = nuisance_inputs(
            model, self.nominal, modes, directory, summary, continuum_bias)
        if jer_up_ratios is not None:
            ratios = np.asarray(jer_up_ratios)
            if ratios.shape != (*self.rate.shape[:2], 2) or not np.all(np.isfinite(ratios) & (ratios > 0.)):
                raise ValueError("Expected two positive JER yield ratios for every category and process.")
            index = self.rate.shape[-1]
            template = self.records[0]
            for suffix in ("jer1", "jer2"):
                record = dict.fromkeys(template)
                record.update(nuisance=suffix, group="jet_resolution", category="/".join(CATEGORIES),
                              processes="/".join(modes), source="B-tag-weighted full MC replay; see jer_responses.csv")
                self.records.insert(index, record)
                index += 1
            self.rate = np.concatenate((self.rate, np.log(ratios)), axis=-1)
        self.signal_total = self.nominal[:, 0, :].sum(axis=1)
        self.bias_shape = bias[:, None] * self.nominal[:, 0, :] / self.signal_total[:, None]
        self.n_cont = len(model.nominal)
        self.n_rates = self.rate.shape[-1]
        self.size = self.n_cont + len(self.records)
        _, jac = model.prediction(model.nominal, 1.)
        self.cont_scale = 1. / np.sqrt(np.sum(jac[:, :-1]**2 / counts[:, None], axis=0))
        self.bounds = (tuple(((lo - p) / s, (hi - p) / s)
                             for (lo, hi), p, s in zip(model.bounds, model.nominal, self.cont_scale, strict=True))
                       + ((-NUISANCE_BOUND, NUISANCE_BOUND),) * len(self.records))
        expected, _ = self.prediction(np.zeros(self.size), np.ones(len(modes)))
        if not np.allclose(expected, counts, rtol=1e-10, atol=1e-11):
            raise ValueError("The zero-nuisance systematic model does not reproduce the SM spectrum.")

    def prediction(self, values, production_scales, scale_derivative=None):
        end_rate = self.n_cont + self.n_rates
        end_shape = end_rate + len(CATEGORIES)
        cont_params = self.model.nominal + values[:self.n_cont] * self.cont_scale
        background, cont_jac = self.model.prediction(cont_params, 0., fixed_higgs=np.zeros_like(self.counts))
        rate_response = np.exp(self.rate @ values[self.n_cont:end_rate])
        rate = production_scales * rate_response
        templates = self.nominal.copy()
        signal_derivative = np.zeros((len(CATEGORIES), self.model.bin_count))
        for i, nominal in enumerate(self.shapes):
            probability, derivative = gaussian_morph(self.model.edges, nominal, values[end_rate + i])
            templates[i, 0, :] = self.signal_total[i] * probability
            signal_derivative[i] = rate[i, 0] * self.signal_total[i] * derivative
        higgs = np.einsum("cp,cpb->cb", rate, templates)
        spur = self.bias_shape * values[end_shape:, None]
        expected = background + (higgs + spur).ravel()
        jac = np.zeros((len(expected), self.size + (scale_derivative is not None)))
        jac[:, :self.n_cont] = cont_jac[:, :-1] * self.cont_scale
        jac[:, self.n_cont:end_rate] = np.einsum("cp,cpb,cpn->cbn", rate, templates, self.rate).reshape(
            len(expected), self.n_rates)
        for i in range(len(CATEGORIES)):
            rows = slice(i * self.model.bin_count, (i + 1) * self.model.bin_count)
            jac[rows, end_rate + i] = signal_derivative[i]
            jac[rows, end_shape + i] = self.bias_shape[i]
        if scale_derivative is not None:
            jac[:, -1] = np.einsum("cp,cpb->cb", rate_response * scale_derivative, templates).ravel()
        return expected, jac

    def fit(self, scales):
        return self.fit_spectrum(scales, self.counts, np.zeros(len(self.records))).fun

    def fit_spectrum(self, scales, counts, auxiliary, start=None):
        """Profile the continua and nuisances for a given spectrum and auxiliary data."""
        return self.optimize(partial(self.prediction, production_scales=scales), counts, auxiliary,
                             self.bounds, start)

    def optimize(self, predict, counts, auxiliary, bounds, start=None):
        def objective(values):
            expected, jac = predict(values)
            # Continue the objective with its tangent during invalid trial steps.
            # The returned fit is explicitly required to have positive Poisson means.
            positive = np.maximum(expected, 1e-8)
            score = 1. - counts / positive
            constrained = slice(self.n_cont, self.size)
            residuals = values[constrained] - auxiliary
            nll = (poisson_half_deviance(counts, positive) + (expected - positive) @ score
                   + .5 * (residuals @ residuals))
            grad = jac.T @ score
            grad[constrained] += residuals
            return nll, grad

        opts = {"maxiter": 600, "gtol": 1e-7, "ftol": 1e-13, "maxls": 50}
        if start is None:
            start = np.r_[np.zeros(self.n_cont), auxiliary]
        result = minimize(objective, start, jac=True, method="L-BFGS-B",
                          bounds=bounds, options=opts)
        expected, _ = predict(result.x)
        if not result.success or np.any(expected <= 0.):
            # In an empty toy bin the tangent extension can favor a negative mean.
            # Refit with explicit Poisson-domain constraints in that case.
            positive_means = {"type": "ineq", "fun": lambda values: predict(values)[0] - 1e-7,
                              "jac": lambda values: predict(values)[1]}
            result = minimize(objective, result.x, jac=True, method="SLSQP", bounds=bounds,
                              constraints=[positive_means], options={"maxiter": 500, "ftol": 1e-10})
            expected, _ = predict(result.x)
        fitted_nuisances = result.x[self.n_cont:self.size]
        if (not result.success or not np.isfinite(result.fun) or np.any(expected <= 0.)
                or np.any(np.abs(fitted_nuisances) >= NUISANCE_BOUND - 1e-3)):
            worst = np.argmax(np.abs(fitted_nuisances))
            raise ValueError(
                f"Invalid systematic profile optimum: {result.message}; "
                f"NLL={result.fun:g}; minimum bin expectation={expected.min():g}; "
                f"{self.records[worst]['nuisance']}={fitted_nuisances[worst]:g}"
            )
        return result


def mu_scales(mu, modes):
    return np.array([mu if name == "ttH" else 1. for name in modes])


def kappa_scales(kappa, coupling):
    production, partial, total = coupling.rates(kappa)
    if coupling.invalid_reasons(production, partial, total):
        raise ValueError(f"Invalid coupling model at {kappa:g}.")
    return np.maximum(0., list(production.values())) * (max(0., partial["gammagamma"]) / total)


class SystematicProfile:
    def __init__(self, likelihood, scales):
        self.likelihood, self.scales = likelihood, scales
        self.cache = {}
        self.sm_nll = likelihood.fit(scales(1.))
        if abs(self.sm_nll) > 1e-8:
            raise ValueError("The systematic likelihood failed its SM Asimov closure check.")
        self.cache[1.] = 0.

    def q(self, value):
        if value not in self.cache:
            q = 2. * (self.likelihood.fit(self.scales(value)) - self.sm_nll)
            if q < -1e-7:
                raise ValueError("A systematic fit improved on the generating SM point.")
            self.cache[value] = max(0., q)
        return self.cache[value]


def mu_interval(profile, cutoff):
    def difference(mu):
        return profile.q(mu) - cutoff
    lower = brentq(difference, 0., 1.) if difference(0.) > 0. else 0.
    upper = 2.
    while difference(upper) < 0.:
        upper *= 2.
        if upper > 1e4:
            raise ValueError("Could not bracket the upper signal-strength interval endpoint.")
    return [float(lower), float(brentq(difference, 1., upper))]


def minimum_on_grid(evaluate, grid):
    """Refine sampled minima and check the endpoints of a physical segment."""
    values = np.array([evaluate(point) for point in grid])
    best = np.argmin(values)
    candidates = [(values[best], grid[best])]
    for i, value in enumerate(values):
        lo, hi = max(0, i - 1), min(i + 1, len(values) - 1)
        if value > min(values[lo:hi + 1]):
            continue
        if values[lo] == value == values[hi]:
            continue
        refined = minimize_scalar(evaluate, method="bounded", bounds=(grid[lo], grid[hi]),
                                  options={"xatol": 1e-5})
        if not refined.success:
            raise ValueError("Could not refine a pseudoexperiment profile minimum.")
        candidates.append((refined.fun, refined.x))
    return min(candidates)


def fit_toy(job, likelihood, modes, coupling_grids):
    parameter, injected, toy, counts, auxiliary = job
    if parameter == "mu_ttH":
        scales = partial(mu_scales, modes=modes)
    else:
        scales = partial(kappa_scales, coupling=import_module("10_coupling_analysis"))
    cache = {}

    def evaluate(point):
        if point not in cache:
            start = cache[min(cache, key=lambda prior: abs(prior - point))].x if cache else None
            cache[point] = likelihood.fit_spectrum(scales(point), counts, auxiliary, start)
        return cache[point].fun

    try:
        constrained = evaluate(injected)
        if parameter == "mu_ttH":
            grid = sorted({0., .5, 1., 1.5, 2., 3., 4., injected})
            while evaluate(grid[-1]) < evaluate(grid[-2]):
                if grid[-1] >= 1024.:
                    raise ValueError("Could not bracket the signal-strength minimum.")
                grid.append(2. * grid[-1])
            grids = [grid]
        else:
            grids = [np.unique(np.r_[grid, injected]) if grid[0] < injected < grid[-1] else grid
                     for grid in coupling_grids]
        unrestricted, best = min(minimum_on_grid(evaluate, grid) for grid in grids)
    except ValueError as error:
        raise ValueError(f"{parameter}={injected:g}, toy {toy}: {error}") from error
    return dict(parameter=parameter, injected=injected, toy=toy, best_fit=float(best),
                q_at_truth=float(2. * (constrained - unrestricted)),
                total_low=int(counts[:likelihood.model.bin_count].sum()),
                total_high=int(counts[likelihood.model.bin_count:].sum()))


def poisson_coverage(likelihood, modes, coupling, segments, n_toys, seed, step, workers):
    """Check pointwise coverage at nominal nuisance truth with fluctuated auxiliary data."""
    rng = np.random.default_rng(seed)
    datasets = {}
    jobs = []
    for parameter, injected in COVERAGE_POINTS:
        # The two SM hypotheses have identical expectations and share each toy.
        key = "sm" if injected == 1. else (parameter, injected)
        if key not in datasets:
            scales = (mu_scales(injected, modes) if parameter == "mu_ttH"
                      else kappa_scales(injected, coupling))
            means, _ = likelihood.prediction(np.zeros(likelihood.size), scales)
            if not np.all(np.isfinite(means) & (means > 0.)):
                raise ValueError("Invalid generating spectrum for Poisson coverage.")
            datasets[key] = (rng.poisson(means, size=(n_toys, len(means))),
                             rng.standard_normal((n_toys, len(likelihood.records))))
        jobs.extend((parameter, injected, i, counts, auxiliary)
                    for i, (counts, auxiliary) in enumerate(zip(*datasets[key], strict=True)))

    grids = [np.linspace(lo, hi, max(3, int(np.ceil((hi - lo) / step)) + 1))
             for lo, hi, valid in segments if valid]
    fit = partial(fit_toy, likelihood=likelihood, modes=modes, coupling_grids=grids)
    if workers == 1:
        rows = list(map(fit, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(fit, jobs, chunksize=4))

    coverage = []
    for parameter, injected in COVERAGE_POINTS:
        q = np.array([r["q_at_truth"] for r in rows
                      if (r["parameter"], r["injected"]) == (parameter, injected)])
        if len(q) != n_toys or not np.all(np.isfinite(q) & (q >= 0.)):
            raise ValueError("Incomplete or invalid pseudoexperiment profiles.")
        for level, cutoff in CUTOFFS.items():
            covered = int(np.count_nonzero(q <= cutoff))
            wilson = binomtest(covered, n_toys).proportion_ci(confidence_level=.95, method="wilson")
            coverage.append(dict(parameter=parameter, injected=injected, interval_level=int(level),
                                 cutoff_q=cutoff, covered=covered, toys=n_toys, coverage=covered / n_toys,
                                 coverage_mc_95_lower=float(wilson.low), coverage_mc_95_upper=float(wilson.high)))
    return rows, coverage


class CouplingToyFit:
    """Jointly fit kappa and nuisances from starts in each region of the yield curve."""

    def __init__(self, likelihood, coupling, segments):
        self.likelihood = likelihood
        polynomials = [*coupling.PRODUCTION.values(), coupling.PARTIAL_WIDTHS["gammagamma"],
                       coupling.TOTAL_WIDTH]
        self.coefficients = np.array([np.pad(p.coef, (0, 3 - len(p.coef))) for p in polynomials])
        self.basins = []
        templates = likelihood.nominal.transpose(1, 0, 2).reshape(len(coupling.PRODUCTION), -1)
        continuum = likelihood.counts - templates.sum(axis=0)
        _, derivatives = likelihood.prediction(np.zeros(likelihood.size), np.ones(len(templates)))
        nuisance = derivatives[:, :likelihood.n_cont] / np.sqrt(likelihood.counts[:, None])
        self.cont_basis, _ = np.linalg.qr(nuisance)
        self.weights = 1. / np.sqrt(likelihood.counts)
        for lo, hi, valid in segments:
            if not valid:
                continue
            grid = np.linspace(lo, hi, int(np.ceil((hi - lo) / .08)) + 1)
            scales = np.array([self.scales(k)[0] for k in grid])
            means = continuum + scales @ templates
            high = means[:, likelihood.model.bin_count:].sum(axis=1)
            extrema = np.flatnonzero(np.diff(np.sign(np.diff(high))) != 0.) + 1
            edges = [0, *extrema, len(grid) - 1]
            projected_means = self.project(means)
            for left, right in zip(edges[:-1], edges[1:], strict=True):
                self.basins.append((grid[left:right + 1], projected_means[left:right + 1]))

    def project(self, means):
        standardized = means * self.weights
        return standardized - (standardized @ self.cont_basis) @ self.cont_basis.T

    def scales(self, kappa):
        values = self.coefficients @ np.array([1., kappa, kappa**2])
        slopes = self.coefficients @ np.array([0., 1., 2. * kappa])
        ratio = max(0., values[-2]) / values[-1]
        derivative = (slopes[-2] - ratio * slopes[-1]) / values[-1]
        production = np.maximum(values[:-2], 0.)
        return production * ratio, slopes[:-2] * ratio + production * derivative

    def fit(self, injected, counts, auxiliary):
        likelihood = self.likelihood
        fixed = likelihood.fit_spectrum(self.scales(injected)[0], counts, auxiliary)
        best_nll, best_k = fixed.fun, injected
        target = self.project(counts)
        for grid, means in self.basins:
            index = np.argmin(np.sum((means - target)**2, axis=1))
            center = grid[index]
            # Scale the free coordinate by the local slope of the projected spectrum.
            a, b = max(0, index - 1), min(len(grid) - 1, index + 1)
            slope = np.linalg.norm(means[b] - means[a]) / (grid[b] - grid[a])
            scale = 1. / max(1., slope)
            bounds = (*likelihood.bounds, ((grid[0] - center) / scale, (grid[-1] - center) / scale))

            def predict(params):
                yields, derivative = self.scales(center + scale * params[-1])
                return likelihood.prediction(params[:-1], yields, derivative * scale)

            if grid[0] <= injected <= grid[-1]:
                start = np.r_[fixed.x, (injected - center) / scale]
                result = likelihood.optimize(predict, counts, auxiliary, bounds, start)
                if result.fun < best_nll:
                    best_nll, best_k = result.fun, center + scale * result.x[-1]
            start = np.r_[np.zeros(likelihood.n_cont), auxiliary, 0.]
            result = likelihood.optimize(predict, counts, auxiliary, bounds, start)
            if result.fun < best_nll:
                best_nll, best_k = result.fun, center + scale * result.x[-1]
        return best_k, 2. * (fixed.fun - best_nll)


def calibration_toy(job, fitter):
    injected, toy, counts, aux = job
    try:
        best, q = fitter.fit(injected, counts, aux)
    except ValueError as error:
        raise ValueError(f"Coupling calibration at kappa_t={injected:g}, toy {toy}: {error}") from error
    if not np.isfinite(q) or q < 0.:
        raise ValueError(f"Invalid calibration statistic at kappa_t={injected:g}, toy {toy}.")
    return dict(kappa_t=injected, toy=toy, best_fit=float(best), q_at_truth=float(q))


def coupling_ensemble(points, n_toys, rng, fitter, executor):
    """Generate toys at fixed nominal nuisance truth, with repeated auxiliary data."""
    likelihood = fitter.likelihood
    fit = partial(calibration_toy, fitter=fitter)
    rows = []
    for kappa in points:
        means, _ = likelihood.prediction(np.zeros(likelihood.size), fitter.scales(kappa)[0])
        counts = rng.poisson(means, size=(n_toys, len(means)))
        auxiliary = rng.standard_normal((n_toys, len(likelihood.records)))
        jobs = ((kappa, i, n, z) for i, (n, z) in enumerate(zip(counts, auxiliary, strict=True)))
        fits = map(fit, jobs) if executor is None else executor.map(fit, jobs, chunksize=8)
        rows.extend(fits)
        print(f"Completed {n_toys} toys at kappa_t={kappa:.4f}.", flush=True)
    return rows


class CalibratedProfile:
    """Profile statistic minus a piecewise linear critical value on each physical segment."""

    def __init__(self, profile, knots, critical_values):
        self.profile = profile
        self.curves = list(zip(knots, critical_values, strict=True))

    def cutoff(self, point):
        for x, y in self.curves:
            if x[0] <= point <= x[-1]:
                return np.interp(point, x, y)
        raise ValueError(f"No calibrated threshold at kappa_t={point:g}.")

    def q(self, point):
        return self.profile.q(point) - self.cutoff(point)


def calibrate_coupling(stage, likelihood, profile, coupling, segments, args, *,
                       calibration_points=KAPPA_CALIBRATION_POINTS, checks=KAPPA_VALIDATION_POINTS):
    fitter = CouplingToyFit(likelihood, coupling, segments)
    physical = [(lo, hi) for lo, hi, valid in segments if valid]
    knots = [np.array([lo, *[k for k in calibration_points if lo < k < hi], hi])
             for lo, hi in physical]
    validation_points = [k for k in checks
                         if any(lo <= k <= hi for lo, hi in physical)]
    seed = np.random.SeedSequence([args.seed, 2026, 11])
    train_rng, validation_rng = map(np.random.default_rng, seed.spawn(2))

    def generate(executor):
        print("Calibrating the coupling thresholds.", flush=True)
        train = coupling_ensemble(np.concatenate(knots), args.calibration_toys, train_rng, fitter, executor)
        print("Checking coverage with an independent ensemble.", flush=True)
        validation = coupling_ensemble(validation_points, args.calibration_validation_toys,
                                       validation_rng, fitter, executor)
        return train, validation

    if args.jobs == 1:
        train, validation = generate(None)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            train, validation = generate(executor)

    training_q = {k: sorted(row["q_at_truth"] for row in train if row["kappa_t"] == k)
                  for k in np.concatenate(knots)}
    validation_q = {k: np.array([row["q_at_truth"] for row in validation if row["kappa_t"] == k])
                    for k in validation_points}
    thresholds, coverage, results = [], [], {}
    grids = [np.unique(np.r_[x, np.linspace(x[0], x[-1], int(np.ceil((x[-1] - x[0]) / args.step)) + 1)])
             for x in knots]
    lower, upper = segments[0][0], segments[-1][1]
    for label, asymptotic in CUTOFFS.items():
        level = int(label) / 100.
        rank = int(np.ceil((args.calibration_toys + 1) * level))
        critical = [[training_q[k][rank - 1] for k in x] for x in knots]
        calibrated = CalibratedProfile(profile, knots, critical)
        refined = [coupling.augment_grid(calibrated, grid)[0] for grid in grids]
        results[label] = coupling.intervals(calibrated, refined, 0., lower, upper)
        for x, cutoffs in zip(knots, critical, strict=True):
            thresholds.extend(dict(kappa_t=float(k), level=label, cutoff_q=cutoff, rank=rank,
                                   toys=args.calibration_toys) for k, cutoff in zip(x, cutoffs, strict=True))
        for k, q in validation_q.items():
            cutoff = float(calibrated.cutoff(k))
            covered = int(np.count_nonzero(q <= cutoff))
            bounds = binomtest(covered, len(q)).proportion_ci(confidence_level=.95, method="wilson")
            coverage.append(dict(kappa_t=k, level=label, cutoff_q=cutoff, toys=len(q), covered=covered,
                                 coverage=covered / len(q), coverage_mc_95_lower=float(bounds.low),
                                 coverage_mc_95_upper=float(bounds.high),
                                 asymptotic_coverage=float(np.mean(q <= asymptotic)),
                                 nominal_in_mc_interval=bool(bounds.low <= level <= bounds.high)))

    write_csv(stage / "kappa_calibrated_thresholds.csv", thresholds)
    write_csv(stage / "kappa_calibrated_coverage.csv", coverage)
    write_csv(stage / "kappa_calibration_toys.csv",
              [dict(ensemble=name, **row) for name, rows in (("calibration", train), ("validation", validation))
               for row in rows])
    return dict(expected_profile_intervals=results, calibration_toys_per_point=args.calibration_toys,
                validation_toys_per_point=args.calibration_validation_toys, seed=args.seed,
                validation=coverage, coverage_scope="Pointwise at nominal nuisance truth.",
                threshold_method="Empirical order statistic ceil((n+1)*level), interpolated separately "
                                 "within each physical segment. Independent validation at knots and interior points.")


def local_uncertainties(likelihood, components, scale_derivative):
    """Compute local Fisher errors for each nuisance group around the SM point."""
    expected, gradient = likelihood.prediction(np.zeros(likelihood.size), np.ones(len(components)))
    gradients = {"mu_ttH": components[0], "kappa_t": scale_derivative @ components}
    groups = {r["group"] for r in likelihood.records}
    n_cont = likelihood.n_cont
    masks = {"statistical_only": [], "all_available": list(range(n_cont, likelihood.size))}
    masks.update({group: [n_cont + i for i, r in enumerate(likelihood.records) if r["group"] == group]
                  for group in sorted(groups)})
    rows = []
    for name, active in masks.items():
        nuisance_gradient = gradient[:, [*range(n_cont), *active]]
        for parameter, derivative in gradients.items():
            jac = np.column_stack((nuisance_gradient, derivative))
            priors = np.r_[np.zeros(n_cont), np.ones(len(active)), 0.]
            information = jac.T @ (jac / expected[:, None]) + np.diag(priors)
            error = np.sqrt(np.linalg.inv(information)[-1, -1])
            rows.append(dict(parameter=parameter, included_uncertainty=name, local_sigma_at_sm=float(error)))
    return rows


def plot_profiles(stage, mu_rows, kappa_rows, segments):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, rows, key, label in zip(axs, (mu_rows, kappa_rows), ("mu_ttH", "kappa_t"),
                                    (r"$\mu_{t\bar{t}H}$", r"$\kappa_t$"), strict=True):
        for field, title in (("statistical_only", "Statistical only"), ("all_available", "With available systematics")):
            x = [row[key] for row in rows]
            y = [row[field] if row[field] is not None else np.nan for row in rows]
            ax.plot(x, y, label=title)
        for cutoff, style in zip(CUTOFFS.values(), ("--", ":"), strict=True):
            ax.axhline(cutoff, color="0.5", linestyle=style)
        if key == "kappa_t":
            for lo, hi, valid in segments:
                if not valid:
                    ax.axvspan(lo, hi, color="0.9")
        ax.set(xlabel=label, ylabel=r"$2\Delta\mathrm{NLL}$", ylim=(-.1, 8.))
        ax.legend(fontsize=8)
    fig.suptitle("Blinded SM Asimov profiles")
    fig.savefig(stage / "systematic_profiles.png", dpi=150)
    plt.close(fig)


def analyze(stage, config, scan, model, components, counts, mass_dir, mass_summary, coupling, args):
    modes = tuple(coupling.PRODUCTION)
    likelihood = SystematicLikelihood(model, components, counts, modes, mass_dir, mass_summary,
                                      continuum_bias=args.continuum_bias)
    reference_mu = import_module("09_likelihood_analysis").Profile(model, counts)
    reference_k = coupling.CouplingProfile(model, components, counts)
    inclusive_mu = SystematicProfile(likelihood, lambda mu: mu_scales(mu, modes))
    inclusive_k = SystematicProfile(likelihood, lambda k: kappa_scales(k, coupling))
    mu_profiles = {"statistical_only": reference_mu, "all_available": inclusive_mu}
    k_profiles = {"statistical_only": reference_k, "all_available": inclusive_k}
    mu_results = {key: {"intervals": {level: mu_interval(profile, bound) for level, bound in CUTOFFS.items()},
                        "expected_asymptotic_significance": float(np.sqrt(profile.q(0.)))}
                  for key, profile in mu_profiles.items()}
    if not np.allclose(mu_results["statistical_only"]["intervals"]["68"],
                       config["sm_asimov_mu_profile_68_interval"], rtol=0., atol=1e-6):
        raise ValueError("The statistical-only mu fit does not reproduce script 09.")
    minimum, maximum = scan["scan_range"]
    segments = coupling.scan_segments(minimum, maximum)
    grids, k_rows = {key: [] for key in k_profiles}, []
    for lo, hi, valid in segments:
        grid = np.linspace(lo, hi, max(3, int(np.ceil((hi - lo) / args.step)) + 1))
        if valid:
            grid = np.unique(np.r_[grid, [value for value in (-1., 0., 1.) if lo < value < hi]])
            for key, profile in k_profiles.items():
                refined, _ = coupling.augment_grid(profile, grid)
                grids[key].append(refined)
        else:
            k_rows.extend(dict(kappa_t=k, model_valid=False, statistical_only=None, all_available=None)
                          for k in grid[1:-1])
    k_results = {key: {level: coupling.intervals(profile, grids[key], bound, minimum, maximum)
                       for level, bound in CUTOFFS.items()} for key, profile in k_profiles.items()}
    for level, expected in scan["expected_profile_intervals"].items():
        actual = k_results["statistical_only"][level]
        if len(expected) != len(actual) or any(not np.allclose(
                [a["lower"], a["upper"]], [b["lower"], b["upper"]], rtol=0., atol=1e-6)
                for a, b in zip(actual, expected, strict=True)):
            raise ValueError("The statistical-only coupling fit does not reproduce script 10.")

    for k in sorted(set(reference_k.cache) | set(inclusive_k.cache)):
        if not coupling.invalid_reasons(*coupling.rates(k)):
            k_rows.append(dict(kappa_t=k, model_valid=True, statistical_only=reference_k.q(k),
                               all_available=inclusive_k.q(k)))
    k_rows.sort(key=lambda row: row["kappa_t"])
    max_mu = max(result["intervals"]["95"][1] for result in mu_results.values())
    mu_rows = [dict(mu_ttH=mu, **{key: profile.q(mu) for key, profile in mu_profiles.items()})
               for mu in np.linspace(0., 1.1 * max_mu, 81)]
    derivative = (kappa_scales(1.0001, coupling) - kappa_scales(.9999, coupling)) / .0002
    write_csv(stage / "nuisance_inputs.csv", likelihood.records)
    write_csv(stage / "local_uncertainty_comparison.csv", local_uncertainties(likelihood, components, derivative))
    write_csv(stage / "mu_profile_comparison.csv", mu_rows)
    write_csv(stage / "coupling_profile_comparison.csv", k_rows)
    plot_profiles(stage, mu_rows, k_rows, segments)
    coverage_result = None
    if args.toys_per_injection:
        print(f"Fitting {args.toys_per_injection} Poisson toys per injection for each parameter.", flush=True)
        toys, coverage = poisson_coverage(likelihood, modes, coupling, segments, args.toys_per_injection,
                                          args.seed, args.toy_kappa_step, args.jobs)
        write_csv(stage / "poisson_toy_fits.csv", toys)
        write_csv(stage / "poisson_coverage.csv", coverage)
        coverage_result = dict(toys_per_injection=args.toys_per_injection, seed=args.seed,
                               coupling_grid_max_spacing=args.toy_kappa_step,
                               method="Pointwise coverage at nominal nuisance truth, with Poisson spectra and "
                                      "independent Gaussian auxiliary measurements fluctuated in every experiment. "
                                      "The two SM injections share toys.",
                               intervals="Membership from q at the injected value relative to the global profile "
                                         "minimum, using the unchanged asymptotic cutoffs.",
                               summary=coverage)
    calibration = (calibrate_coupling(stage, likelihood, inclusive_k, coupling, segments, args)
                   if args.calibrate_kappa else None)
    return dict(mu_ttH=mu_results, kappa_t=k_results, nuisance_count=len(likelihood.records),
                sm_joint_deviance_with_available_systematics=2. * inclusive_mu.sm_nll,
                poisson_coverage=coverage_result, kappa_t_calibration=calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--likelihood-dir", type=Path, default=Path("results/likelihood_analysis"))
    parser.add_argument("--coupling-dir", type=Path, default=Path("results/coupling_analysis"))
    parser.add_argument("--output-dir", type=Path, help="New directory for the blinded systematic study.")
    parser.add_argument("--continuum-bias", choices=("control", "analytic"), default="control",
                        help="Use the adopted control-based allowances or reproduce the earlier analytic study.")
    parser.add_argument("--step", type=float, default=.05, help="Maximum spacing in the Asimov coupling scan.")
    parser.add_argument("--toys-per-injection", type=int,
                        help="Ordinary coverage toys per injection. Defaults to 500, or 0 for calibration mode.")
    parser.add_argument("--calibrate-kappa", action="store_true", help="Calibrate coupling-only thresholds with toys.")
    parser.add_argument("--calibration-toys", type=int, default=240, help="Training toys per coupling knot.")
    parser.add_argument("--calibration-validation-toys", type=int, default=240,
                        help="Independent toys per coupling validation point.")
    parser.add_argument("--seed", type=int, default=12911, help="Seed for spectra and auxiliary measurements.")
    parser.add_argument("--toy-kappa-step", type=float, default=.35,
                        help="Maximum coupling grid spacing before refining each toy's minima.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel toy-fit processes.")
    args = parser.parse_args()
    if args.toys_per_injection is None:
        args.toys_per_injection = 0 if args.calibrate_kappa else 500
    if not (np.isfinite(args.step) and args.step > 0.
            and np.isfinite(args.toy_kappa_step) and args.toy_kappa_step > 0.):
        parser.error("Coupling grid spacings must be positive and finite.")
    if args.toys_per_injection < 0 or args.seed < 0 or args.jobs < 1:
        parser.error("Toy count and seed must be nonnegative, and at least one job is required.")
    if args.calibrate_kappa and (args.calibration_toys < 19 or args.calibration_validation_toys < 1):
        parser.error("Calibration requires at least 19 training toys and at least one validation toy per point.")
    try:
        coupling = import_module("10_coupling_analysis")
        loaded = inputs(PROJECT_ROOT / args.likelihood_dir, PROJECT_ROOT / args.coupling_dir, coupling)
        default = "systematic_analysis"
        if args.continuum_bias == "control":
            default += "_control_bias"
        if args.calibrate_kappa:
            default += "_kappa_calibration"
        elif args.toys_per_injection:
            default += "_coverage"
        if loaded[0]["subset"]:
            default += "_preview"
        output = PROJECT_ROOT / (args.output_dir or Path("results") / default)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            stage.mkdir()
            summary = dict(
                blinded=True, inference="expected only", model="C", continuum_families=loaded[0]["continuum_families"],
                continuum_bias_model=args.continuum_bias,
                likelihood_dir=args.likelihood_dir.as_posix(), coupling_dir=args.coupling_dir.as_posix(),
                coupling_scan_max_grid_spacing=args.step,
                nuisance_model="Unit Gaussians, log-normal rate response, normalized ttH Gaussian shape morph, and additive spurious signal",
                theory_correlation="Common BR, rate correlation across categories, common WH charge and common single-top Higgs priors; independent remaining inclusive rates",
                fit_scope="SM Asimov profile intervals conditional on the available nuisance model and nominal continuum families",
                unresolved_before_unblinding=OPEN_ITEMS,
                versions={"python": sys.version.split()[0], "numpy": np.__version__,
                          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                **analyze(stage, *loaded, coupling, args),
            )
            (stage / "systematic_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Blinded systematic analysis failed: {error}\n")
    for label, result in summary["mu_ttH"].items():
        print(f"{label}: expected 68% mu interval {result['intervals']['68']}")
    if summary["poisson_coverage"]:
        for row in summary["poisson_coverage"]["summary"]:
            print(f"{row['parameter']}={row['injected']:g}, {row['interval_level']}% interval: "
                  f"{row['covered']}/{row['toys']} covered ({row['coverage']:.1%})")
    if summary["kappa_t_calibration"]:
        for level, intervals in summary["kappa_t_calibration"]["expected_profile_intervals"].items():
            print(f"Expected calibrated {level}% kappa_t set: " +
                  " U ".join(f"[{i['lower']:.4f}, {i['upper']:.4f}]" for i in intervals))
    print(f"Saved blinded systematic results to {output}")


if __name__ == "__main__":
    main()
