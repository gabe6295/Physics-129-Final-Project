"""Measure the photon-only expectation using frozen diphoton cuts and sideband data."""

import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from event_selection_common import PROJECT_ROOT, accepted_photons, tight_isolated_photons, selected_diphoton


def baseline():
    directory = PROJECT_ROOT / "data/processed/events"
    summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
    totals = defaultdict(lambda: dict(entries=0, lower=0, upper=0, peak_mc=0., peak_mc_sumw2=0., sumw=0.))
    fields = ["photon_pt", "photon_eta", "photon_phi", "photon_e", "photon_isTightID", "photon_isTightIso"]
    for record in summary["files"]:
        if record["group"] not in ("data", "nominal-mc"):
            continue
        collision = record["group"] == "data"
        name = "collision" if collision else record["mode"]
        result = totals[name]
        with pq.ParquetFile(directory / record["output"]) as source:
            if source.metadata.num_rows != record["entries_written"]:
                raise ValueError("Extraction row count changed.")
            for batch in source.iter_batches(batch_size=250_000,
                                             columns=fields + ([] if collision else ["weight_base"])):
                events = ak.from_arrow(batch)
                quality = ak.sum(accepted_photons(events) & tight_isolated_photons(events), axis=1) >= 2
                events = events[quality]
                _, pt, _, mass, _ = selected_diphoton(events)
                selected = ak.fill_none(
                    (mass > 105.) & (mass < 160.) & (pt[:, 0] > .35 * mass) & (pt[:, 1] > .25 * mass), False
                )
                mass = ak.to_numpy(mass[selected])
                result["entries"] += len(mass)
                if collision:
                    result["lower"] += int(np.count_nonzero(mass < 120.))
                    result["upper"] += int(np.count_nonzero(mass >= 130.))
                else:
                    weights = ak.to_numpy(events.weight_base[selected])
                    result["sumw"] += float(weights.sum())
                    peak = weights[(mass >= 120.) & (mass < 130.)]
                    result["peak_mc"] += float(peak.sum())
                    result["peak_mc_sumw2"] += float(peak @ peak)
        print(f"Photon baseline: {record['output']}", flush=True)
    with (PROJECT_ROOT / "data/processed/selected_events/cutflow.csv").open(encoding="utf-8") as stream:
        import csv
        for row in csv.DictReader(stream):
            if row["stage"] != "photon_pt_over_mass":
                continue
            result = totals[row["process"]]
            if result["entries"] != int(row["entries"]):
                raise ValueError(f"Photon-only cutflow failed for {row['process']}.")
            if row["sample_group"] == "nominal-mc":
                np.testing.assert_allclose(result["sumw"], float(row["sumw"]), rtol=1e-10, atol=1e-11)
    category = import_module("07_optimize_categories")
    data = totals["collision"]
    slope, transfer = category.continuum_transfer([data["lower"], data["upper"]])
    return dict(
        scope="Frozen photon quality, acceptance, mass and pT/m cuts; collision sidebands only for inference.",
        mc_weights="Uncorrected signed base weights, matched to the category-optimization convention.",
        selected=dict(totals), continuum_transfer=transfer, slope_per_gev=slope,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("report/data/photon_baseline.json"))
    args = parser.parse_args()
    path = PROJECT_ROOT / args.output
    if path.exists():
        parser.error("The baseline output already exists.")
    result = baseline()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
