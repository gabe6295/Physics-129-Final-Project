"""Freeze the blinded analysis and exercise the observed fit core on synthetic counts."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mass_model_common import CATEGORIES, PEAK, SIDEBANDS


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "config" / "observed_fit_freeze.json"
DETECTOR = ROOT / "results" / "blinded_detector_fit"
COUPLING = ROOT / "results" / "blinded_detector_coupling"
CATEGORIES_DIR = ROOT / "results" / "category_optimization"
detector_coupling = import_module("11d_detector_coupling")
coupling_code = import_module("10_coupling_analysis")
systematics = import_module("11_systematic_analysis")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_configuration():
    categories = read_json(CATEGORIES_DIR / "category_summary.json")
    bdt = ROOT / categories["bdt_dir"]
    model = read_json(DETECTOR / "mass_model" / "mass_model_summary.json")
    calibration = read_json(COUPLING / "coupling_summary.json")
    if (categories["baseline"] != "C" or categories["subset"] or model["blinded"] is not True
            or calibration["blinded"] is not True or calibration["tight_peak_observations_used"] is not False
            or ROOT / calibration["detector_input"] != DETECTOR
            or model["score_threshold"] != categories["models"]["C"]["threshold"]):
        raise ValueError("The BDT, detector templates, and coupling calibration must be from the same blinded setup.")
    paths = [
        CATEGORIES_DIR / "category_summary.json", bdt / "training_summary.json", bdt / "bdt_C.ubj",
        DETECTOR / "summary.json", DETECTOR / "jer_responses.csv",
        COUPLING / "coupling_summary.json", COUPLING / "kappa_calibrated_thresholds.csv",
        COUPLING / "kappa_calibrated_coverage.csv",
        *(DETECTOR / "mass_model" / name for name in (
            "mass_model_summary.json", "mass_model_bins.csv", "higgs_templates.csv",
        )),
        *(ROOT / "scripts" / name for name in (
            "event_selection_common.py", "03_event_selection.py", "04_feature_engineering.py",
            "mass_model_common.py", "09_likelihood_analysis.py", "10_coupling_analysis.py",
            "11_systematic_analysis.py", "11b_jet_resolution.py", "11c_detector_fit.py",
            "11d_detector_coupling.py", "12_observed_fits.py",
        )),
    ]
    return dict(
        model="C", btag_working_point_percent=70, btag_min_quantile=4, bdt_threshold=model["score_threshold"],
        mass_edges_gev=model["edges_gev"], peak_window_gev=list(PEAK), sidebands_gev=[list(x) for x in SIDEBANDS],
        continuum_families=detector_coupling.d.stat.FAMILIES, bias_events=systematics.CONTROL_BIAS_EVENTS,
        nuisance_count=calibration["nuisance_count"], kappa_scan=calibration["scan"], profile_step=.05,
        mu_cutoffs=systematics.CUTOFFS, kappa_intervals="Interpolate frozen toy thresholds within physical segments.",
        mu_discovery_significance="One-sided asymptotic sqrt(q0).",
        limitations=["Fixed single-top Higgs acceptance as a function of kappa_t.",
                     "Prior validation found undercoverage at -0.55 and 0.7 for 68%, and 6.75 for 95%.",
                     "Jet resolution changes category yields with nominal MET and diphoton shapes."],
        real_input_gate="Separate explicit authorization and a collision-spectrum builder are required.",
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
    )


class SpectrumProfile:
    def __init__(self, likelihood, scales, counts, grid):
        self.likelihood = likelihood
        self.scales = scales
        self.counts = counts
        self.aux = np.zeros(len(likelihood.records))
        self.fits = {}
        self.minimum, self.best_fit = systematics.minimum_on_grid(self.evaluate, grid)

    def evaluate(self, point):
        if point not in self.fits:
            self.fits[point] = self.likelihood.fit_spectrum(self.scales(point), self.counts, self.aux).fun
        return self.fits[point]

    def q(self, point):
        q = 2. * (self.evaluate(point) - self.minimum)
        if q < -1e-6:
            raise ValueError("A scan point improved on the fitted profile minimum.")
        return max(0., q)


def fit_spectra(likelihood, modes, coupling, counts, config, thresholds):
    """Fit one shared category-major array of observed-style counts."""
    if counts.shape != likelihood.counts.shape or not np.all(
            np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))):
        raise ValueError("Expected one complete integer spectrum for each frozen category.")
    mu_initial = np.linspace(0., 8., 81)
    mu = SpectrumProfile(likelihood, lambda x: systematics.mu_scales(x, modes), counts, mu_initial)
    hi = mu_initial[-1]
    while mu.best_fit == hi or mu.q(hi) <= max(config["mu_cutoffs"].values()):
        hi *= 2.
        if hi > 10_000.:
            raise ValueError("Could not bracket the signal-strength confidence set.")
        mu_initial = np.r_[mu_initial, np.linspace(hi / 2., hi, 41)[1:]]
        mu = SpectrumProfile(likelihood, lambda x: systematics.mu_scales(x, modes), counts, mu_initial)
    mu_grid = np.unique(np.r_[mu_initial, mu.best_fit])
    low, high = config["kappa_scan"]
    if coupling.scan_segments(low, high) != [(low, high, True)]:
        raise ValueError("The frozen coupling domain must be physical throughout.")
    k_grid = np.unique(np.r_[np.linspace(low, high, int(np.ceil((high-low)/config["profile_step"])) + 1),
                             [float(row["kappa_t"]) for row in thresholds], -1., 0., 1.])
    kappa = SpectrumProfile(likelihood, lambda x: systematics.kappa_scales(x, coupling), counts, k_grid)
    np.testing.assert_allclose(mu.evaluate(1.), kappa.evaluate(1.), atol=1e-9, rtol=0.)
    kappa_grid = np.unique(np.r_[k_grid, kappa.best_fit])
    levels = {}
    for label in config["mu_cutoffs"]:
        selected = [r for r in thresholds if r["level"] == label]
        knots = [float(r["kappa_t"]) for r in selected]
        values = [float(r["cutoff_q"]) for r in selected]
        if knots[0] != low or knots[-1] != high or np.any(np.diff(knots) <= 0.):
            raise ValueError("Frozen toy thresholds do not cover the coupling scan.")
        adjusted = systematics.CalibratedProfile(kappa, [knots], [values])
        refined = coupling.augment_grid(adjusted, kappa_grid)[0]
        levels[label] = coupling.intervals(adjusted, [refined], 0., low, high)
    q0 = mu.q(0.)
    fits = dict(
        mu_ttH=dict(best_fit=float(mu.best_fit), q0=q0, significance_sigma=float(np.sqrt(q0)),
                    intervals={level: coupling.intervals(mu, [mu_grid], value, 0., hi)
                               for level, value in config["mu_cutoffs"].items()}),
        kappa_t=dict(best_fit=float(kappa.best_fit), intervals=levels),
    )
    scans = [dict(parameter=name, value=x, twice_delta_nll=profile.q(x))
             for name, profile in (("mu_ttH", mu), ("kappa_t", kappa)) for x in sorted(profile.fits)]
    return fits, scans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="Create the fixed analysis manifest if absent.")
    parser.add_argument("--synthetic-only", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/observed_fit_dry_run"))
    args = parser.parse_args()
    output = ROOT / args.output_dir
    if output.exists():
        parser.error("Choose a new --output-dir.")
    config = frozen_configuration()
    if args.freeze:
        with FREEZE.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2)
            stream.write("\n")
    if config != read_json(FREEZE):
        raise ValueError("Frozen inputs or settings changed.")
    coupling = coupling_code.atlas_width_model()
    likelihood, modes = detector_coupling.load_fit(DETECTOR, coupling)
    seed = 12913
    counts = np.random.default_rng(seed).poisson(likelihood.counts)
    counts.flags.writeable = False
    thresholds = systematics.read_csv(COUPLING / "kappa_calibrated_thresholds.csv")
    fits, scans = fit_spectra(likelihood, modes, coupling, counts, config, thresholds)
    rows = []
    edges = likelihood.model.edges
    for category in CATEGORIES:
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            i = len(rows)
            rows.append(dict(category=category, mass_low_gev=lo, mass_high_gev=hi,
                             synthetic_count=int(counts[i]), generating_sm_mean=float(likelihood.counts[i])))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        systematics.write_csv(stage / "synthetic_spectra.csv", rows)
        systematics.write_csv(stage / "profiles.csv", scans)
        report = dict(synthetic=True, tight_peak_observations_used=False, seed=seed,
                      injected_sm_mu_and_kappa=1., shared_spectra_sha256=digest(stage / "synthetic_spectra.csv"),
                      freeze_sha256=digest(FREEZE), bins_per_category=likelihood.model.bin_count, **fits)
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
