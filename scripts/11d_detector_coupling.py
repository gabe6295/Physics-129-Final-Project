"""Fit and calibrate the blinded detector-updated top Yukawa profile."""

import argparse
from importlib import import_module
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mass_model_common import CATEGORIES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
c = import_module("10_coupling_analysis")
s = import_module("11_systematic_analysis")
d = import_module("11c_detector_fit")
ACCEPTANCE_REFERENCE = "https://cds.cern.ch/record/1754508/files/ATLAS-HIGG-2013-25.pdf#page=9"
TH_BENCHMARK = {"tHjb": .14, "tWH": .20}
BOUNDS = (-10., 10.)


def load_fit(directory, coupling):
    detector = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if detector["blinded"] is not True or detector["tight_peak_observations_used"] is not False:
        raise ValueError("A blinded detector-update bundle is required.")
    if detector["continuum_bias"] != s.CONTROL_BIAS_EVENTS:
        raise ValueError("The detector bundle uses different continuum bias constraints.")
    modes = tuple(coupling.PRODUCTION)
    model_dir = directory / "mass_model"
    summary, model, components, counts = d.read_detector_mass_model(model_dir, modes)
    rows = s.read_csv(directory / "jer_responses.csv")
    by_key = {(r["category"], r["process"], r["variation"]): float(r["ratio"]) for r in rows}
    keys = set(itertools.product(CATEGORIES, modes, ("jer1", "jer2")))
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("Expected exactly two JER responses per category and production mode.")
    ratios = [[[by_key[category, mode, jet] for jet in ("jer1", "jer2")] for mode in modes]
              for category in CATEGORIES]
    likelihood = s.SystematicLikelihood(model, components, counts, modes, model_dir, summary, jer_up_ratios=ratios)
    return likelihood, modes


def expected_intervals(profile, coupling, grid):
    refined, _ = coupling.augment_grid(profile, grid)
    return {level: coupling.intervals(profile, [refined], cutoff, *BOUNDS)
            for level, cutoff in s.CUTOFFS.items()}


def assess_acceptance(likelihood, modes, coupling, grid):
    """Stress the selected tH response using external efficiency variation sizes."""
    inventory = json.loads((PROJECT_ROOT / "data/metadata/root_inventory.json").read_text(encoding="utf-8"))
    t_h_samples = [r for r in inventory["files"]
                   if "thjb125" in r["name"].casefold() or "twh125" in r["name"].casefold()]
    if not all(any(r["mode"] == mode for r in t_h_samples) for mode in TH_BENCHMARK):
        raise ValueError("The single-top Higgs sample inventory does not match the nominal model.")
    census = [{"name": r["name"], "dsid": r["dsid"], "group": r["group"],
               "reweight_candidates": [b for b in r["branches"] if any(
                   token in b.casefold() for token in ("kappa", "lhe", "reweight", "generatorweights"))]}
              for r in t_h_samples]
    benchmark = np.array([TH_BENCHMARK.get(m, 0.) for m in modes])
    stresses = {}
    for name, signs in (("coherent_up", (1., 1.)), ("coherent_down", (-1., -1.)),
                        ("low_up_high_down", (1., -1.)), ("low_down_high_up", (-1., 1.))):
        variation = np.array(signs)[:, None] * benchmark

        def scales(kappa):
            strength = np.tanh((kappa - 1.)**2)
            return s.kappa_scales(kappa, coupling)[None, :] * (1. + strength * variation)

        profile = s.SystematicProfile(likelihood, scales)
        stresses[name] = expected_intervals(profile, coupling, grid)
    totals = likelihood.nominal.sum(axis=-1)
    shares = {}
    for kappa in (-1., 0., 1., 5.):
        rates = s.kappa_scales(kappa, coupling) * totals
        shares[str(kappa)] = {cat: float(row[benchmark > 0].sum() / row.sum())
                              for cat, row in zip(CATEGORIES, rates, strict=True)}
    return dict(
        local_sample_audit=census,
        conclusion="No matched kappa-varied samples or dedicated reweights identified for these categories. "
                   "The alternative tHjb sample changes shower/generator; it is not a kappa variation.",
        nominal_acceptance="Fixed per production mode and BDT category.",
        benchmark_source=ACCEPTANCE_REFERENCE,
        illustrative_max_fractional_shifts=TH_BENCHMARK,
        stress_definition="Run 1 variation sizes used as sensitivity benchmarks only. Multiply the selected rate "
                          "by 1 +/- benchmark*tanh((kappa_t-1)^2), coherently or oppositely across categories. "
                          "These stresses are not confidence bounds on this analysis's efficiencies.",
        stress_expected_asymptotic_intervals=stresses,
        tH_fraction_of_selected_resonant_yield=shares,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-dir", type=Path, default=Path("results/blinded_detector_fit"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/blinded_detector_coupling"))
    parser.add_argument("--calibration-toys", type=int, default=240)
    parser.add_argument("--calibration-validation-toys", type=int, default=240)
    parser.add_argument("--seed", type=int, default=12912)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--step", type=float, default=.05)
    args = parser.parse_args()
    if (args.calibration_toys < 19 or args.calibration_validation_toys < 1 or args.jobs < 1
            or args.seed < 0 or not np.isfinite(args.step) or args.step <= 0.):
        parser.error("Invalid calibration ensemble or scan settings.")
    out = PROJECT_ROOT / args.output_dir
    if out.exists():
        parser.error("Choose a new --output-dir.")
    coupling = c.atlas_width_model()
    segments = coupling.scan_segments(*BOUNDS)
    if segments != [(*BOUNDS, True)]:
        raise ValueError("The ATLAS width model is not physical across the intended scan.")
    likelihood, modes = load_fit(PROJECT_ROOT / args.detector_dir, coupling)
    profile = s.SystematicProfile(likelihood, lambda k: s.kappa_scales(k, coupling))
    grid = np.unique(np.r_[np.linspace(*BOUNDS, int(np.ceil(20. / args.step)) + 1), -1., 0., 1.])
    knots = tuple(sorted(set(s.KAPPA_CALIBRATION_POINTS) | {4.35, 4.7, 5.22}))
    checks = tuple(sorted(set(s.KAPPA_VALIDATION_POINTS) | {4.5, 4.9}))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        intervals = expected_intervals(profile, coupling, grid)
        acceptance = assess_acceptance(likelihood, modes, coupling, grid)
        print("Nominal scan and tH acceptance stress fits completed.", flush=True)
        calibration = s.calibrate_coupling(stage, likelihood, profile, coupling, segments, args,
                                           calibration_points=knots, checks=checks)
        s.write_csv(stage / "kappa_profile.csv", [dict(kappa_t=float(x), twice_delta_nll=float(profile.q(x)))
                                                  for x in sorted(profile.cache)])
        result = dict(blinded=True, tight_peak_observations_used=False, detector_input=args.detector_dir.as_posix(),
                      decay_width_source=c.ATLAS_WIDTH_SOURCE, scan=list(BOUNDS), physical_segments=segments,
                      width_coefficients_ascending={k: p.coef.tolist()
                                                    for k, p in coupling.PARTIAL_WIDTHS.items()},
                      total_width_coefficients_ascending=coupling.TOTAL_WIDTH.coef.tolist(),
                      nuisance_count=len(likelihood.records), continuum_bias=s.CONTROL_BIAS_EVENTS,
                      best_fit=1., sm_closure_deviance=2. * profile.sm_nll,
                      expected_asymptotic_intervals=intervals, acceptance=acceptance, calibration=calibration)
        (stage / "coupling_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(out)
    for level, bands in calibration["expected_profile_intervals"].items():
        print(f"{level}% calibrated: " + " U ".join(f"[{r['lower']:.4f}, {r['upper']:.4f}]" for r in bands))


if __name__ == "__main__":
    main()
