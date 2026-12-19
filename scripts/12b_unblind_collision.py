"""Build the authorized real tight spectrum and call both frozen fit paths."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import norm
import xgboost as xgb

from mass_model_common import CATEGORIES


core = import_module("12_observed_fits")
feature_code = import_module("04_feature_engineering")
KEYS = ("runNumber", "eventNumber")


def peak_scores(config):
    categories = core.read_json(core.CATEGORIES_DIR / "category_summary.json")
    bdt_dir = core.ROOT / categories["bdt_dir"]
    training = core.read_json(bdt_dir / "training_summary.json")
    info = training["models"][config["model"]]
    feature_dir = core.ROOT / training["tight_features"]
    features = core.read_json(feature_dir / "feature_summary.json")
    selected_dir = core.ROOT / features["input_dir"]
    selected = core.read_json(selected_dir / "selection_summary.json")
    if (features["subset"] or selected["subset"]
            or any(x["btag_working_point_percent"] != config["btag_working_point_percent"]
                   for x in (features, selected))
            or selected["btag_min_quantile"] != config["btag_min_quantile"]):
        raise ValueError("Expected the full archived tight selection at the frozen tagging point.")
    lo, hi = config["peak_window_gev"]
    window = [("m_yy", ">=", lo), ("m_yy", "<", hi)]
    table = pq.read_table(feature_dir / "features.parquet",
                          filters=[("sample_group", "=", "data"), ("process", "=", "collision"), *window],
                          columns=[*KEYS, "m_yy", "weight_base", *info["features"]])
    masses = table["m_yy"].to_numpy()
    keys = list(zip(*(table[k].to_pylist() for k in KEYS), strict=True))
    if (len(keys) != len(set(keys)) or not np.all((lo <= masses) & (masses < hi))
            or not np.all(table["weight_base"].to_numpy() == 1.)):
        raise ValueError("The peak feature table must contain unique, unit-weight tight collision events.")

    # Verify the archived peak feature rows against the frozen feature code and
    # the independently stored nominal tight selection before applying the BDT.
    expected = {}
    indices = [feature_code.FEATURES.index(name) for name in info["features"]]
    for file in selected["files"]:
        if file["sample_group"] != "data":
            continue
        name = file["output"]
        if Path(name).name != name or Path(name).suffix != ".parquet":
            raise ValueError("Unexpected tight-selection input filename.")
        part = pq.read_table(selected_dir / name, filters=window)
        for row in part.to_pylist():
            key = tuple(row[x] for x in KEYS)
            if key in expected or row["sample_group"] != "data" or row["weight_base"] != 1.:
                raise ValueError("Duplicate or non-collision entry in the tight peak selection.")
            values = feature_code.event_features(row)
            expected[key] = (row["m_yy"], [values[i] for i in indices])
    if set(keys) != set(expected):
        raise ValueError("Tight selection and peak feature event identities differ.")
    values = np.column_stack([table[name].to_numpy() for name in info["features"]]).astype(np.float32)
    np.testing.assert_allclose(masses, [expected[key][0] for key in keys], rtol=0., atol=1e-10)
    np.testing.assert_allclose(values, np.array([expected[key][1] for key in keys], dtype=np.float32),
                               rtol=1e-7, atol=1e-7, equal_nan=True)
    booster = xgb.Booster()
    booster.load_model(bdt_dir / info["file"])
    booster.set_param({"nthread": 2})
    scores = booster.inplace_predict(values, iteration_range=(0, info["best_iteration"] + 1))
    if not np.all(np.isfinite(scores) & (0 <= scores) & (scores <= 1)):
        raise ValueError("Invalid frozen BDT scores.")
    return masses, scores >= config["bdt_threshold"]


def collision_spectrum(config, model):
    lo, hi = config["peak_window_gev"]
    masses, high = peak_scores(config)
    rows = []
    path = core.DETECTOR / "mass_model" / "mass_model_bins.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        frozen_bins = list(csv.DictReader(stream))
    edges = np.array(config["mass_edges_gev"])
    np.testing.assert_array_equal(edges, model.edges)
    for category, selected in zip(CATEGORIES, (~high, high), strict=True):
        observed, _ = np.histogram(masses[selected], bins=edges)
        for i, (left, right) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            frozen = frozen_bins[len(rows)]
            if category != frozen["category"] or (left, right) != (
                    float(frozen["mass_low_gev"]), float(frozen["mass_high_gev"])):
                raise ValueError("Frozen sideband bin order differs from the likelihood.")
            peak = left >= lo and right <= hi
            stored = frozen["tight_count"]
            if (peak and stored != "") or (not peak and (observed[i] or not stored.isdecimal())):
                raise ValueError("Tight counts did not come from the intended peak or sideband source.")
            rows.append(dict(category=category, mass_low_gev=left, mass_high_gev=right,
                             window="peak" if peak else "sideband",
                             observed_count=int(observed[i]) if peak else int(stored)))
    if sum(r["observed_count"] for r in rows if r["window"] == "peak") != len(masses):
        raise ValueError("The categorized histogram omitted a peak event.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unblind-tight-peak", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/observed_fits"))
    args = parser.parse_args()
    output = core.ROOT / args.output_dir
    if output.exists():
        parser.error("Choose a new --output-dir.")
    config = core.read_json(core.FREEZE)
    if core.frozen_configuration() != config:
        raise ValueError("Frozen inputs or settings changed. The collision peak was not read.")
    coupling = core.coupling_code.atlas_width_model()
    likelihood, modes = core.detector_coupling.load_fit(core.DETECTOR, coupling)
    rows = collision_spectrum(config, likelihood.model)
    counts = np.array([row["observed_count"] for row in rows])
    counts.flags.writeable = False
    thresholds = core.systematics.read_csv(core.COUPLING / "kappa_calibrated_thresholds.csv")
    fits, scans = core.fit_spectra(likelihood, modes, coupling, counts, config, thresholds)
    fits["mu_ttH"]["local_p_value_asymptotic"] = float(norm.sf(fits["mu_ttH"]["significance_sigma"]))
    totals = {c: {w: sum(r["observed_count"] for r in rows if (r["category"], r["window"]) == (c, w))
                  for w in ("sideband", "peak")} for c in CATEGORIES}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        core.systematics.write_csv(stage / "collision_spectra.csv", rows)
        core.systematics.write_csv(stage / "profiles.csv", scans)
        report = dict(synthetic=False, tight_peak_observations_used=True, peak_window_gev=config["peak_window_gev"],
                      freeze_sha256=core.digest(core.FREEZE),
                      shared_spectra_sha256=core.digest(stage / "collision_spectra.csv"),
                      bins_per_category=likelihood.model.bin_count, event_counts=totals,
                      limitations=config["limitations"], **fits)
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        stage.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
