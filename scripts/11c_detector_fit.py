"""Build b-tag-weighted templates and fit the blinded signal strength with JER."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import xgboost as xgb

from mass_model_common import CATEGORIES, PEAK, SIDEBANDS


replay = import_module("11b_jet_resolution")
mass = import_module("08_mass_modeling")
stat = import_module("09_likelihood_analysis")
syst = import_module("11_systematic_analysis")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tagging_correction(btag, ftag):
    """Recover the positive continuous SF when the two release branches differ only in sign."""
    negative = btag < 0.
    if (not np.all(np.isfinite(btag) & (btag != 0.))
            or not np.all(np.isfinite(ftag[negative]) & (ftag[negative] > 0.))
            or not np.allclose(-btag[negative], ftag[negative], atol=1e-7, rtol=1e-6)):
        raise ValueError("A stored b-tag factor cannot be reconciled with the released FTAG value.")
    return np.where(negative, ftag, btag), int(np.count_nonzero(negative))


def corrected_inputs(category_dir, files):
    data, summary, scales = mass.read_blinded(category_dir)
    factors = {}
    for f in files:
        path = PROJECT_ROOT / "data/processed/selected_events" / f["output"]
        rows = pq.ParquetFile(path).read(columns=[
            "runNumber", "eventNumber", "ScaleFactor_BTAG", "ScaleFactor_FTAG", "jet_pt", "n_selected_jets",
        ]).to_pylist()
        for r in rows:
            key = int(f["dsid"]), r["runNumber"], r["eventNumber"]
            if key in factors or len(r["jet_pt"]) != r["n_selected_jets"]:
                raise ValueError("Nominal b-tag jet collection or event keys disagree.")
            factors[key] = r["ScaleFactor_BTAG"], r["ScaleFactor_FTAG"]
    is_mc = data["sample_group"] == "nominal-mc"
    factor = np.ones(len(is_mc))
    btag, ftag = np.array([factors[int(data["dsid"][i]), data["runNumber"][i], data["eventNumber"][i]]
                          for i in np.flatnonzero(is_mc)]).T
    factor[is_mc], repaired = tagging_correction(btag, ftag)
    for name in ("weight_base", "ttH_test_weight", "ttH_validation_weight"):
        data[name] = data[name] * factor
    return data, summary, scales, repaired


def jet_responses(category_dir, categories, files, modes):
    """Measure positive rate ratios using matched signed MC in each migration."""
    bdt = PROJECT_ROOT / categories["bdt_dir"]
    info = replay.read_json(bdt / "training_summary.json")["models"]["C"]
    booster = xgb.Booster()
    booster.load_model(bdt / info["file"])
    booster.set_param({"nthread": 2})
    columns = [replay.FEATURES.FEATURES.index(f) for f in info["features"]]
    source_rows = pq.read_table(category_dir / "category_assignments.parquet",
                                filters=[("sample_group", "=", "nominal-mc")],
                                columns=["source_file", "source_entry", "score_C", "category_C"]).to_pylist()
    by_source = {}
    for r in source_rows:
        by_source.setdefault(r["source_file"], {})[r["source_entry"]] = (r["score_C"], r["category_C"])
    ratios = np.empty((len(CATEGORIES), len(modes), 2))
    rows = []
    repairs = {}
    for file in files:
        process = file["mode"]
        states, weights, peak, factors = replay.replay(
            file, booster, columns, info["best_iteration"], categories["models"]["C"]["threshold"],
            by_source[file["path"]])
        used = np.any(states > 0, axis=0)
        btag = np.ones(len(weights))
        btag[used], repairs[process] = tagging_correction(*factors[used].T)
        weights = weights * btag
        for i, category in enumerate(CATEGORIES):
            for j, name in enumerate(replay.VARIANTS[1:]):
                before, after = states[0] == i + 1, states[j + 1] == i + 1
                nominal, varied = weights[before].sum(), weights[after].sum()
                if min(nominal, varied) <= 0.:
                    raise ValueError(f"Nonpositive JER template normalization in {process}/{category}/{name}.")
                ratios[i, modes.index(process), j] = varied / nominal
                rows.append(dict(process=process, category=category, variation=name,
                                 nominal_sumw=float(nominal), varied_sumw=float(varied), ratio=float(varied/nominal),
                                 nominal_peak_fraction=float(weights[before & peak].sum()/nominal),
                                 varied_peak_fraction=float(weights[after & peak].sum()/varied),
                                 paired_mc_error=float(np.linalg.norm(weights[before ^ after]))))
        print(f"B-tag-weighted JER responses: {process}", flush=True)
    return ratios, rows, repairs


def build_mass_model(stage, category_dir, categories, scales, data):
    edges, core = mass.mass_edges(5., 1.)
    details = mass.analyze(stage, data, edges, core, 0, 8208)
    summary = dict(blinded=True, model="C", peak_window_gev=PEAK, sidebands_gev=SIDEBANDS,
                   edges_gev=edges.tolist(), subset=False, category_dir=category_dir.as_posix(),
                   score_threshold=categories["models"]["C"]["threshold"],
                   target_luminosity_fb_inverse=categories["target_luminosity_fb_inverse"],
                   ttH_split_scales=scales, categories=details,
                   mc_weight="weight_base * one tagging factor; matching FTAG used for negative BTAG")
    (stage / "mass_model_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def read_detector_mass_model(model_dir, modes):
    summary, model = stat.read_mass_model(model_dir)
    table = syst.read_csv(model_dir / "higgs_templates.csv")
    components = np.array([[float(r["template_yield"]) for category in CATEGORIES for r in table
                            if r["category"] == category
                            and r["process"] == ("ttH_test" if mode == "ttH" else mode)]
                           for mode in modes])
    counts = model.prediction(model.nominal, 1.)[0]
    np.testing.assert_allclose(components[0], model.signal, atol=1e-12)
    np.testing.assert_allclose(components[1:].sum(axis=0), model.resonant, atol=1e-12)
    return summary, model, components, counts


def fit_signal_strength(stage, model_dir, modes, ratios):
    summary, model, components, counts = read_detector_mass_model(model_dir, modes)
    profiles = {"statistical_only": stat.Profile(model, counts)}
    for name, effects in (("without_jer", None), ("with_jer", ratios)):
        likelihood = syst.SystematicLikelihood(model, components, counts, modes, model_dir, summary,
                                               jer_up_ratios=effects)
        if effects is not None:
            syst.write_csv(stage / "nuisance_inputs.csv", likelihood.records)
            for i in range(2):
                point = np.zeros(likelihood.size)
                point[likelihood.n_cont + likelihood.n_rates - 2 + i] = 1.
                actual = likelihood.prediction(point, np.ones(len(modes)))[0]
                continuum = model.prediction(model.nominal, 0., fixed_higgs=np.zeros_like(counts))[0]
                target = np.einsum("cpb,cp->cb", likelihood.nominal, effects[:, :, i]).ravel() + continuum
                np.testing.assert_allclose(actual, target, atol=1e-11)
        profiles[name] = syst.SystematicProfile(likelihood, lambda mu: syst.mu_scales(mu, modes))
    fits = {name: dict(intervals={level: syst.mu_interval(p, q) for level, q in syst.CUTOFFS.items()},
                       expected_significance=float(np.sqrt(p.q(0.)))) for name, p in profiles.items()}
    syst.write_csv(stage / "mu_profile.csv", [{"mu_ttH": x, **{name: p.q(x) for name, p in profiles.items()}}
                                               for x in np.linspace(0., 4., 81)])
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/blinded_detector_fit"))
    args = parser.parse_args()
    output = PROJECT_ROOT / args.output_dir
    if output.exists():
        parser.error("Choose a new --output-dir.")
    category_dir = PROJECT_ROOT / "results/category_optimization"
    files = [f for f in replay.read_json(PROJECT_ROOT / "data/processed/events/run_summary.json")["files"]
             if f["group"] == "nominal-mc"]
    modes = tuple(import_module("10_coupling_analysis").PRODUCTION)
    if len(files) != len(modes) or {f["mode"] for f in files} != set(modes):
        raise ValueError("Expected one input file for each nominal Higgs mode.")
    data, categories, scales, repairs = corrected_inputs(category_dir, files)
    if categories["subset"]:
        raise ValueError("Expected the full blinded category bundle.")
    ratios, responses, replay_repairs = jet_responses(category_dir, categories, files, modes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "complete"
        model_dir = stage / "mass_model"
        model_dir.mkdir(parents=True)
        build_mass_model(model_dir, category_dir, categories, scales, data)
        fits = fit_signal_strength(stage, model_dir, modes, ratios)
        syst.write_csv(stage / "jer_responses.csv", responses)
        result = dict(blinded=True, tight_peak_observations_used=False, coupling_fit_run=False,
                      mc_weight="weight_base times ScaleFactor_BTAG for positive products; "
                                "matching positive FTAG used in place of negative products",
                      repaired_btag_in_nominal_template_input=repairs, repaired_btag_in_replay=replay_repairs,
                      continuum_bias=syst.CONTROL_BIAS_EVENTS,
                      jer_model="Two independent unit Gaussians, each shared across modes/categories. "
                                "Per-mode/category yield response is up_ratio ** theta, with reciprocal down. "
                                "Fixed nominal b-tag factors and MET in shifted replay. Nominal diphoton shapes.",
                      mu_ttH=fits)
        (stage / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
