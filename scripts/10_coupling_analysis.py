"""Profile the scalar top Yukawa modifier on the blinded BDT C SM Asimov data."""

from __future__ import annotations

import argparse
import csv
from functools import partial
from importlib import import_module
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
import numpy as np
from numpy.polynomial import Polynomial
import scipy
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

from mass_model_common import CATEGORIES, PEAK

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path("data/metadata/atlas_gamgam_manifest.json")
BR_GAMMAGAMMA_SM = .00228
ROUNDOFF = 1e-12

# Dickinson Tables 2.3–2.4 with all other coupling modifiers fixed to one.
# Normalize the rounded polynomials at the SM point.
def sm_normalized(coefficients):
    polynomial = Polynomial(coefficients)
    return polynomial / polynomial(1.)


PRODUCTION = {
    "ttH": sm_normalized([0., 0., 1.]),
    "tHjb": sm_normalized([3.58, -5.21, 2.63]),
    "tWH": sm_normalized([2.31, -4.22, 2.91]),
    "ggH": sm_normalized([.002, -.04, 1.04]),
    "VBF": sm_normalized([1.]),
    "W+H": sm_normalized([1.]),
    "W-H": sm_normalized([1.]),
    "ZH": sm_normalized([1.]),  # Quark-initiated ZH in the course sample.
    "ggZH": sm_normalized([2.46, -1.90, .46]),
}
DSIDS = dict(ttH="346189", tHjb="346188", tWH="346486", ggH="343981", VBF="346214",
             ZH="345319", ggZH="345061", **{"W+H": "345318", "W-H": "345317"})
PARTIAL_WIDTHS = {
    "gammagamma": sm_normalized([1.59, -.67, .07]),
    "gg": sm_normalized([.01, -.12, 1.11]),
    "Zgamma": sm_normalized([1.12, -.12]),
}
TOTAL_WIDTH = (Polynomial([1.]) + .0856 * (PARTIAL_WIDTHS["gg"] - 1.)
               + BR_GAMMAGAMMA_SM * (PARTIAL_WIDTHS["gammagamma"] - 1.)
               + .00155 * (PARTIAL_WIDTHS["Zgamma"] - 1.))

ATLAS_WIDTH_SOURCE = "https://pure-oai.bham.ac.uk/ws/portalfiles/portal/203751697/ATLAS2023MeasurementProperties.pdf#page=61"
# ATLAS Appendix B, Table 14, with every modifier except kappa_t set to one.
ATLAS_PARTIAL_WIDTHS = {
    "gammagamma": sm_normalized([1.606, -.678, .072]),
    "gg": sm_normalized([.012, -.123, 1.111]),
    "Zgamma": sm_normalized([1.121, -.125, .004]),
}
ATLAS_TOTAL_WIDTH = (Polynomial([1.]) + .082 * (ATLAS_PARTIAL_WIDTHS["gg"] - 1.)
                     + .0023 * (ATLAS_PARTIAL_WIDTHS["gammagamma"] - 1.)
                     + .0015 * (ATLAS_PARTIAL_WIDTHS["Zgamma"] - 1.))


def rates(kappa, *, widths=PARTIAL_WIDTHS, total=TOTAL_WIDTH):
    production = {name: float(p(kappa)) for name, p in PRODUCTION.items()}
    partial = {name: float(p(kappa)) for name, p in widths.items()}
    return production, partial, float(total(kappa))


def invalid_reasons(production, partial, total):
    reasons = [f"negative {name} production ratio" for name, value in production.items() if value < -ROUNDOFF]
    reasons.extend(f"negative {name} partial width" for name, value in partial.items() if value < -ROUNDOFF)
    if total <= 0.:
        reasons.append("nonpositive total width")
    return reasons


def scan_segments(lower, upper, *, widths=PARTIAL_WIDTHS, total=TOTAL_WIDTH):
    """Partition the requested range at model roots before sampling the likelihood."""
    edges = {lower, upper}
    for polynomial in (*PRODUCTION.values(), *widths.values(), total):
        edges.update(float(root.real) for root in polynomial.roots()
                     if abs(root.imag) < ROUNDOFF and lower < root.real < upper)
    edges = sorted(edges)
    segments = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        valid = not invalid_reasons(*rates((lo + hi) / 2., widths=widths, total=total))
        if segments and segments[-1][2] == valid:
            segments[-1] = (segments[-1][0], hi, valid)
        else:
            segments.append((lo, hi, valid))
    return segments


def atlas_width_model():
    """Resolved ATLAS widths for the detector-updated fit and calibration."""
    return SimpleNamespace(
        PRODUCTION=PRODUCTION, PARTIAL_WIDTHS=ATLAS_PARTIAL_WIDTHS, TOTAL_WIDTH=ATLAS_TOTAL_WIDTH,
        rates=partial(rates, widths=ATLAS_PARTIAL_WIDTHS, total=ATLAS_TOTAL_WIDTH),
        scan_segments=partial(scan_segments, widths=ATLAS_PARTIAL_WIDTHS, total=ATLAS_TOTAL_WIDTH),
        invalid_reasons=invalid_reasons, augment_grid=augment_grid, intervals=intervals,
    )


def read_inputs(likelihood_dir):
    """Reconcile the per-mode Higgs templates with script 09's expected-only input."""
    likelihood = import_module("09_likelihood_analysis")
    config = json.loads((likelihood_dir / "likelihood_summary.json").read_text(encoding="utf-8"))
    if (config["blinded"] is not True or config["inference"] != "expected only" or config["model"] != "C"
            or config["continuum_families"] != likelihood.FAMILIES):
        raise ValueError("Expected the blinded script 09 BDT C likelihood bundle.")
    mass_dir = PROJECT_ROOT / config["mass_model_dir"]
    mass_summary, model = likelihood.read_mass_model(mass_dir)
    if (config["edges_gev"] != model.edges.tolist() or config["score_threshold"] != mass_summary["score_threshold"]
            or config["target_luminosity_fb_inverse"] != mass_summary["target_luminosity_fb_inverse"]):
        raise ValueError("The script 09 configuration disagrees with the mass-model inputs.")
    manifest = json.loads((PROJECT_ROOT / MANIFEST).read_text(encoding="utf-8"))
    nominal = [(sample["mode"], sample["dsid"]) for sample in manifest["files"] if sample["group"] == "nominal-mc"]
    if len(nominal) != len(DSIDS) or dict(nominal) != DSIDS:
        raise ValueError("The nominal manifest modes and DSIDs disagree with the coupling model.")

    windows = [(category, lo, hi) for category in CATEGORIES
               for lo, hi in zip(model.edges[:-1], model.edges[1:], strict=True)]
    with (mass_dir / "higgs_templates.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    templates = {}
    for row in rows:
        source = row["process"]
        if source in {"ttH_validation", "other_higgs"}:
            continue  # The validation signal and pooled background are cross-checks.
        mode = "ttH" if source == "ttH_test" else source
        if mode not in PRODUCTION:
            raise ValueError(f"No production modifier for template {mode}.")
        key = (row["category"], float(row["mass_low_gev"]), float(row["mass_high_gev"]))
        by_bin = templates.setdefault(mode, {})
        if key in by_bin:
            raise ValueError(f"Duplicate template bin for {mode}: {key}")
        by_bin[key] = float(row["template_yield"])
    if set(templates) != set(PRODUCTION) or any(set(values) != set(windows) for values in templates.values()):
        raise ValueError("Expected one complete template per nominal production mode.")
    components = np.array([[templates[mode][key] for key in windows] for mode in PRODUCTION])
    if not np.all(np.isfinite(components) & (components >= 0.)):
        raise ValueError("Invalid smoothed signed-MC template yield.")
    if (not np.allclose(components[0], model.signal, rtol=1e-10, atol=1e-12)
            or not np.allclose(components[1:].sum(axis=0), model.resonant, rtol=1e-10, atol=1e-12)):
        raise ValueError("The per-process templates fail to reproduce the script 09 SM yields.")

    with (likelihood_dir / "asimov_mass_bins.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "tight_count" in reader.fieldnames:
            raise ValueError("Expected a synthetic Asimov spectrum without observed counts.")
        asimov = list(reader)
    if [(r["category"], float(r["mass_low_gev"]), float(r["mass_high_gev"])) for r in asimov] != windows:
        raise ValueError("The script 09 Asimov binning disagrees with the process templates.")
    counts = np.array([float(r["asimov_mu_1"]) for r in asimov])
    if not np.allclose(counts, model.prediction(model.nominal, 1.)[0], rtol=1e-10, atol=1e-12):
        raise ValueError("The script 09 Asimov counts fail to reproduce the nominal likelihood.")
    return config, model, components, counts


class CouplingProfile:
    def __init__(self, model, components, counts):
        self.model = model
        self.components = components
        self.counts = counts
        self.cache = {}
        row = self.evaluate(1.)
        if abs(row["half_deviance"]) > 1e-8 or not np.allclose(
                [row[f"yield_scale_{name}"] for name in PRODUCTION], 1., rtol=0., atol=ROUNDOFF):
            raise ValueError("The coupling likelihood failed its SM normalization or Asimov closure check.")
        self.sm_half_deviance = row["half_deviance"]

    def evaluate(self, kappa):
        kappa = float(kappa)
        if kappa not in self.cache:
            production, partial, total = rates(kappa)
            reasons = invalid_reasons(production, partial, total)
            row = dict(kappa_t=kappa, model_valid=not reasons, invalid_reason="; ".join(reasons),
                       diphoton_partial_width_ratio=partial["gammagamma"],
                       gluon_partial_width_ratio=partial["gg"], zgamma_partial_width_ratio=partial["Zgamma"],
                       total_width_ratio=total, diphoton_br_ratio=None, half_deviance=None,
                       **{f"production_ratio_{name}": value for name, value in production.items()},
                       **{f"yield_scale_{name}": None for name in PRODUCTION})
            if not reasons:
                # Remove only floating-point negatives at exact physical roots.
                br_ratio = max(0., partial["gammagamma"]) / total
                scales = br_ratio * np.maximum(0., list(production.values()))
                higgs = scales @ self.components
                fit = self.model.fit(self.counts, fixed_mu=0., fixed_higgs=higgs)
                row.update(diphoton_br_ratio=br_ratio, half_deviance=fit.half_deviance,
                           **{f"yield_scale_{name}": float(scale) for name, scale in zip(PRODUCTION, scales, strict=True)})
            self.cache[kappa] = row
        return self.cache[kappa]

    def q(self, kappa):
        value = self.evaluate(kappa)["half_deviance"]
        if value is None:
            raise ValueError(f"Cannot profile an invalid coupling point at {kappa:g}.")
        difference = 2. * (value - self.sm_half_deviance)
        if difference < -1e-8:
            raise ValueError("The profile found a lower deviance than the generating SM point.")
        return max(0., difference)


def augment_grid(profile, grid):
    """Refine local extrema before looking for threshold crossings."""
    values = [profile.q(kappa) for kappa in grid]
    extrema, minima = [], []
    for i in range(1, len(grid) - 1):
        left, value, right = values[i - 1:i + 2]
        minimum, maximum = value < min(left, right), value > max(left, right)
        if minimum or maximum:
            sign = 1. if minimum else -1.
            point = minimize_scalar(lambda k: sign * profile.q(k), method="bounded",
                                    bounds=(grid[i - 1], grid[i + 1]), options={"xatol": 1e-8})
            if not point.success:
                raise ValueError("Could not refine an extremum of the coupling profile.")
            extrema.append(float(point.x))
            if minimum:
                kappa = 1. if abs(point.x - 1.) < 1e-5 else float(point.x)
                minima.append(dict(kappa_t=kappa, twice_delta_nll=profile.q(kappa)))
    return np.unique(np.r_[grid, extrema]), minima


def intervals(profile, grids, cutoff, lower, upper):
    result = []
    for grid in grids:
        roots = []
        for lo, hi in zip(grid[:-1], grid[1:], strict=True):
            a, b = profile.q(lo) - cutoff, profile.q(hi) - cutoff
            if a == 0.:
                roots.append(lo)
            if a * b < 0.:
                roots.append(brentq(lambda k: profile.q(k) - cutoff, lo, hi, xtol=1e-9))
        boundaries = sorted(set([grid[0], *roots, grid[-1]]))
        for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
            if profile.q((lo + hi) / 2.) <= cutoff:
                lower_kind = ("likelihood_crossing" if lo != grid[0]
                              else "scan_edge" if lo == lower else "model_edge")
                upper_kind = ("likelihood_crossing" if hi != grid[-1]
                              else "scan_edge" if hi == upper else "model_edge")
                result.append(dict(lower=float(lo), upper=float(hi), lower_kind=lower_kind, upper_kind=upper_kind))
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path, profile, segments, lower, upper, cutoffs):
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    annotated_gap = False
    for lo, hi, valid in segments:
        if valid:
            x = sorted(k for k in profile.cache if lo <= k <= hi and profile.cache[k]["model_valid"])
            ax.plot(x, [profile.q(k) for k in x], color="#235683")
        else:
            ax.axvspan(lo, hi, color="0.9", label=None if annotated_gap else "Outside physical domain")
            annotated_gap = True
    for (level, cutoff), style in zip(cutoffs.items(), ("--", ":"), strict=True):
        ax.axhline(cutoff, color="#a55437", linestyle=style, label=f"{level}% profile threshold")
    ax.plot(1., 0., "o", color="#235683", ms=5, label="SM Asimov minimum")
    ax.set(xlim=(lower, upper), ylim=(-.15, 8.), xlabel=r"$\kappa_t$",
           ylabel=r"$2\Delta\mathrm{NLL}$", title="Blinded coupling profile")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(stage, profile, lower, upper, step):
    segments = scan_segments(lower, upper)
    grids, minima = [], []
    for lo, hi, valid in segments:
        grid = np.linspace(lo, hi, max(2, int(np.ceil((hi - lo) / step)) + 1))
        if valid:
            grid = np.unique(np.r_[grid, [k for k in (-1., 0., 1.) if lo < k < hi]])
            fine, local_minima = augment_grid(profile, grid)
            grids.append(fine)
            minima.extend(local_minima)
        else:
            for kappa in grid:
                profile.evaluate(kappa)
    cutoffs = {"68": 1., "95": float(norm.ppf(.975)**2)}
    confidence = {level: intervals(profile, grids, limit, lower, upper) for level, limit in cutoffs.items()}
    if not any(item["lower"] <= 1. <= item["upper"] for item in confidence["68"]):
        raise ValueError("The nominal SM point is missing from its expected interval.")
    if not any(item["kappa_t"] == 1. for item in minima):
        minima.append(dict(kappa_t=1., twice_delta_nll=profile.q(1.)))
    benchmarks = [{"kappa_t": k, "twice_delta_nll": profile.q(k),
                   "diphoton_br_ratio": profile.evaluate(k)["diphoton_br_ratio"]}
                  for k in (-1., 0., 1.) if lower <= k <= upper]
    rows = [dict(row, twice_delta_nll=profile.q(kappa) if row["model_valid"] else None)
            for kappa, row in sorted(profile.cache.items())]
    write_csv(stage / "coupling_profile.csv", rows)
    save_plot(stage / "coupling_profile.png", profile, segments, lower, upper, cutoffs)
    return dict(
        sm_recovery=dict(injected_kappa_t=1., best_fit_kappa_t=1., twice_delta_nll_at_sm=profile.q(1.)),
        scan_range=[lower, upper], max_grid_spacing=step,
        scan_segments=[dict(lower=a, upper=b, model_valid=ok) for a, b, ok in segments],
        profile_cutoffs=cutoffs, expected_profile_intervals=confidence,
        local_minima=sorted(minima, key=lambda item: item["kappa_t"]), benchmarks=benchmarks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--likelihood-dir", type=Path, default=Path("results/likelihood_analysis"))
    parser.add_argument("--output-dir", type=Path, help="New folder for the expected coupling scan.")
    parser.add_argument("--min-kappa", type=float, default=-10.)
    parser.add_argument("--max-kappa", type=float, default=10.)
    parser.add_argument("--step", type=float, default=.025)
    args = parser.parse_args()
    if (not np.isfinite([args.min_kappa, args.max_kappa, args.step]).all()
            or not args.min_kappa < 0. < 1. < args.max_kappa or args.step <= 0.):
        parser.error("The scan must cover both signs and contain the SM point, with positive finite grid spacing.")
    try:
        config, model, components, counts = read_inputs(PROJECT_ROOT / args.likelihood_dir)
        default = "results/coupling_analysis_preview" if config["subset"] else "results/coupling_analysis"
        output = PROJECT_ROOT / (args.output_dir or Path(default))
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
            stage = Path(temporary) / "complete"
            profile = CouplingProfile(model, components, counts)
            stage.mkdir()
            summary = dict(
                blinded=True, inference="expected only", likelihood_dir=args.likelihood_dir.as_posix(),
                model="C", subset=config["subset"], target_luminosity_fb_inverse=config["target_luminosity_fb_inverse"],
                score_threshold=config["score_threshold"], continuum_families=config["continuum_families"],
                model_assumptions="Only the scalar top Yukawa varies; SM decay modes and loop particles; fixed per-mode efficiencies and shapes.",
                uncertainty_scope="Counting statistics with profiled continua and asymptotic profile-likelihood thresholds.",
                invalid_region_treatment="Negative partial widths or rates are outside the rounded model, with no profile or exclusion assigned.",
                nominal_mode_dsids=DSIDS, diphoton_br_sm=BR_GAMMAGAMMA_SM,
                production_coefficients_ascending={name: p.coef.tolist() for name, p in PRODUCTION.items()},
                partial_width_coefficients_ascending={name: p.coef.tolist() for name, p in PARTIAL_WIDTHS.items()},
                total_width_coefficients_ascending=TOTAL_WIDTH.coef.tolist(),
                versions={"python": sys.version.split()[0], "numpy": np.__version__,
                          "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                **analyze(stage, profile, args.min_kappa, args.max_kappa, args.step),
            )
            (stage / "coupling_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            stage.rename(output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Blinded coupling analysis failed: {error}\n")
    for level, ranges in summary["expected_profile_intervals"].items():
        print(f"{level}% expected profile: " + " and ".join(f"[{a['lower']:.5f}, {a['upper']:.5f}]" for a in ranges))
    print(f"Saved expected-only coupling results to {output}")


if __name__ == "__main__":
    main()
