"""Propagate released jet-resolution branches through nominal MC selection and BDT C."""

import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot
import xgboost as xgb

from event_selection_common import PROJECT_ROOT, select_batch

FEATURES = import_module("04_feature_engineering")
STATES = ("rejected", "low", "high")
VARIANTS = ("nominal", "jer1", "jer2")
FACTORS = ("ScaleFactor_BTAG", "ScaleFactor_FTAG")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(file, booster, columns, iteration, threshold, expected):
    """Join each nominal MC row to the original ROOT entry before shifting jets."""
    processed = PROJECT_ROOT / "data/processed/events" / file["output"]
    states = [[] for _ in VARIANTS]
    weights, peak, factors = [], [], []
    nominal_keys = set()
    checked = 0
    with pq.ParquetFile(processed) as source, uproot.open(PROJECT_ROOT / file["path"]) as root:
        tree = root["analysis"]
        if source.metadata.num_rows != tree.num_entries or tree.num_entries != file["entries_written"]:
            raise ValueError("ROOT and processed MC entry counts disagree.")
        for batch in source.iter_batches(batch_size=50_000):
            events = ak.from_arrow(batch)
            entries = np.arange(checked, checked + len(events))
            original = tree.arrays(["eventNumber", "runNumber", "jet_pt", "jet_pt_jer1", "jet_pt_jer2"],
                                   entry_start=checked, entry_stop=checked + len(events))
            if (not np.array_equal(ak.to_numpy(events.source_entry), entries)
                    or any(not ak.all(events[name] == original[name]) for name in ("runNumber", "eventNumber"))
                    or not ak.all(events.jet_pt == original.jet_pt)):
                raise ValueError("ROOT to processed MC provenance or nominal jet momenta disagree.")
            nominal_mass = np.full(len(events), np.nan)
            for i, variant in enumerate(VARIANTS):
                sample = events
                if i:
                    shifted_pt = original[f"jet_pt_{variant}"]
                    if (not ak.all(ak.num(shifted_pt) == ak.num(events.jet_pt))
                            or not ak.all(np.isfinite(shifted_pt) & (shifted_pt > 0.))):
                        raise ValueError(f"Unaligned or invalid {variant} jet momenta.")
                    shifted_energy = events.jet_e * (shifted_pt / events.jet_pt)
                    sample = ak.with_field(ak.with_field(events, shifted_pt, "jet_pt"), shifted_energy, "jet_e")
                selected, masks = select_batch(sample)
                keep = ak.to_numpy(masks["top_preselection"])
                state = np.zeros(len(events), dtype=np.int8)
                if len(selected):
                    values = np.asarray([FEATURES.event_features(row) for row in ak.to_list(selected)])
                    scores = booster.inplace_predict(values[:, columns].astype(np.float32), iteration_range=(0, iteration + 1))
                    if not np.isfinite(scores).all():
                        raise ValueError("Nonfinite frozen BDT score.")
                    state[keep] = 1 + (scores >= threshold)
                    masses = ak.to_numpy(selected.m_yy)
                    overlap = np.isfinite(nominal_mass[keep])
                    np.testing.assert_allclose(nominal_mass[keep][overlap], masses[overlap], rtol=0., atol=1e-10)
                    nominal_mass[keep] = masses
                    if not i:
                        for entry, score in zip(ak.to_list(selected.source_entry), scores, strict=True):
                            nominal_keys.add(entry)
                            if entry in expected:
                                old_score, old_category = expected[entry]
                                if abs(score - old_score) > 1e-6 or STATES[1 + (score >= threshold)] != old_category:
                                    raise ValueError("Nominal score or category differs from the saved BDT output.")
                states[i].append(state)
            checked += len(events)
            weights.append(ak.to_numpy(events.weight_base))
            peak.append((120. <= nominal_mass) & (nominal_mass < 130.))
            factors.append(np.column_stack([ak.to_numpy(events[name]) for name in FACTORS]))
    nominal_selection = PROJECT_ROOT / "data/processed/selected_events" / file["output"]
    saved = pq.ParquetFile(nominal_selection).read(columns=["source_entry"])["source_entry"].to_pylist()
    if nominal_keys != set(saved) or len(nominal_keys) != len(saved) or not set(expected) <= nominal_keys:
        raise ValueError("Nominal rerun did not reproduce the frozen selection.")
    return np.array([np.concatenate(s) for s in states]), np.concatenate(weights), np.concatenate(peak), np.concatenate(factors)


def summarize(process, states, weights, peak, factors):
    yields, migrations, tags = [], [], []
    for region, window in (("full", np.ones(len(weights), dtype=bool)), ("peak", peak)):
        for name, varied in zip(VARIANTS[1:], states[1:], strict=True):
            for i, category in enumerate(STATES[1:], start=1):
                before, after = window & (states[0] == i), window & (varied == i)
                delta = weights[after & ~before].sum() - weights[before & ~after].sum()
                nominal = weights[before].sum()
                yields.append(dict(process=process, window=region, variation=name, category=category,
                                   nominal_entries=int(before.sum()), varied_entries=int(after.sum()),
                                   nominal_sumw=float(nominal), varied_sumw=float(weights[after].sum()),
                                   delta_sumw=float(delta), delta_percent=float(100 * delta / nominal) if nominal else None,
                                   paired_mc_error=float(np.linalg.norm(weights[before ^ after]))))
            for i, before in enumerate(STATES):
                for j, after in enumerate(STATES):
                    if i == j == 0:
                        continue
                    mask = window & (states[0] == i) & (varied == j)
                    migrations.append(dict(process=process, window=region, variation=name,
                                           nominal_category=before, varied_category=after,
                                           entries=int(mask.sum()), sumw=float(weights[mask].sum())))
        for i, category in enumerate(STATES[1:], start=1):
            mask = window & (states[0] == i)
            w, f = weights[mask], factors[mask]
            tags.append(dict(process=process, window=region, category=category, nominal_sumw=float(w.sum()),
                             with_btag_only=float(w @ f[:, 0]), with_ftag_only=float(w @ f[:, 1]),
                             different_factor_entries=int(np.count_nonzero(f[:, 0] != f[:, 1]))))
    return yields, migrations, tags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/jet_resolution"))
    args = parser.parse_args()
    out = PROJECT_ROOT / args.output_dir
    if out.exists():
        parser.error("Choose a new --output-dir.")
    category_dir = PROJECT_ROOT / "results/category_optimization"
    categories = read_json(category_dir / "category_summary.json")
    if categories["subset"] or categories["baseline"] != "C":
        raise ValueError("Expected the full frozen BDT C bundle.")
    threshold = categories["models"]["C"]["threshold"]
    bdt = PROJECT_ROOT / categories["bdt_dir"]
    info = read_json(bdt / "training_summary.json")["models"]["C"]
    booster = xgb.Booster()
    booster.load_model(bdt / info["file"])
    booster.set_param({"nthread": 2})
    columns = [FEATURES.FEATURES.index(f) for f in info["features"]]
    reference = pq.read_table(category_dir / "category_assignments.parquet", filters=[("sample_group", "=", "nominal-mc")],
                              columns=["source_file", "source_entry", "score_C", "category_C"]).to_pylist()
    by_source = {}
    for r in reference:
        by_source.setdefault(r["source_file"], {})[r["source_entry"]] = (r["score_C"], r["category_C"])
    files = read_json(PROJECT_ROOT / "data/processed/events/run_summary.json")["files"]
    nominal = [f for f in files if f["group"] == "nominal-mc"]
    if len(nominal) != 9:
        raise ValueError("Expected nine nominal samples.")
    samples = {}
    for f in nominal:
        print(f"Replaying {f['mode']} ({f['dsid']})", flush=True)
        samples[f["mode"]] = replay(f, booster, columns, info["best_iteration"], threshold, by_source[f["path"]])
    samples["all_Higgs"] = tuple(np.concatenate(values, axis=1 if i == 0 else 0)
                                for i, values in enumerate(zip(*samples.values(), strict=True)))
    tables = list(zip(*(summarize(process, *data) for process, data in samples.items()), strict=True))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "complete"
        stage.mkdir()
        for name, groups in zip(("yield_shifts", "category_migrations", "btag_weight_comparison"), tables, strict=True):
            write_table(stage / f"{name}.csv", [row for group in groups for row in group])
        summary = dict(blinded=True, collision_events_read=0, score_threshold=threshold,
                       nominal_mc_entries=sum(f["entries_written"] for f in nominal),
                       saved_mc_scores_checked=len(reference),
                       jet_energy="Rescaled by shifted pT / nominal pT at fixed eta and phi.",
                       met="Nominal in the primary replay. The skim does not supply matching varied MET.",
                       weights="Signed weight_base; the separate b-tag comparison does not apply either branch.")
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        stage.rename(out)


if __name__ == "__main__":
    main()
