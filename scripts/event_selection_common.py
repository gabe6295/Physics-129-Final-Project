"""Shared diphoton reconstruction, event cuts, and selected-Parquet writer."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BTAG_WORKING_POINT = 70
BTAG_MIN_QUANTILE = 4
STAGES = (
    "input", "two_quality_photons", "diphoton_mass_window", "photon_pt_over_mass",
    "at_least_one_bjet", "hadronic", "leptonic", "top_preselection",
)
BENCHMARK = "btag_only_70"


@dataclass
class Yield:
    entries: int = 0
    sumw: float = 0.0
    sumw2: float = 0.0
    trigP_true_entries: int = 0
    trigP_true_sumw: float = 0.0

    def add(self, mask, weights, trigger):
        selected = weights[mask]
        triggered = weights[mask & trigger]
        self.entries += len(selected)
        self.sumw += float(selected.sum())
        self.sumw2 += float(np.dot(selected, selected))
        self.trigP_true_entries += len(triggered)
        self.trigP_true_sumw += float(triggered.sum())


def outside_crack(abs_eta):
    return ~((abs_eta > 1.37) & (abs_eta < 1.52))


def ranked_indices(pt, accept):
    """Return pT-ranked indices into the original per-event object arrays."""
    return ak.local_index(pt, axis=1)[accept][
        ak.argsort(pt[accept], axis=1, ascending=False, stable=True)
    ]


def accepted_photons(events):
    abs_eta = abs(events.photon_eta)
    return (events.photon_pt > 25) & (abs_eta < 2.37) & outside_crack(abs_eta)


def tight_isolated_photons(events):
    return events.photon_isTightID & events.photon_isTightIso


def selected_diphoton(events, indices=None):
    if indices is None:
        accept = accepted_photons(events) & tight_isolated_photons(events)
        indices = ranked_indices(events.photon_pt, accept)[:, :2]
    pt, eta, phi, energy = (
        ak.values_astype(events[f"photon_{field}"][indices], np.float64)
        for field in ("pt", "eta", "phi", "e")
    )
    energy_sq = ak.sum(energy, axis=1) ** 2
    px = ak.sum(pt * np.cos(phi), axis=1)
    py = ak.sum(pt * np.sin(phi), axis=1)
    pz = ak.sum(pt * np.sinh(eta), axis=1)
    mass_sq = energy_sq - px**2 - py**2 - pz**2
    pair = ak.num(pt, axis=1) == 2
    # Allow float32 rounding at zero mass, while rejecting unphysical candidate masses.
    valid = np.isfinite(mass_sq) & (mass_sq >= -8 * np.finfo(np.float32).eps * energy_sq)
    return indices, pt, pair, ak.mask(np.sqrt(np.maximum(mass_sq, 0)), pair & valid), np.hypot(px, py)


def select_batch(events, photon_indices=None):
    photon_indices, photon_pt, has_pair, mass, pair_pt = selected_diphoton(events, photon_indices)
    in_window = ak.fill_none((mass > 105) & (mass < 160), False)
    pair_pt_ordered = ak.pad_none(photon_pt, 2, axis=1)
    pt_ratios = ak.fill_none(
        (pair_pt_ordered[:, 0] > 0.35 * mass) & (pair_pt_ordered[:, 1] > 0.25 * mass), False
    )
    diphoton = in_window & pt_ratios

    jets = (events.jet_pt > 20) & (abs(events.jet_eta) < 2.5)
    jet_indices = ranked_indices(events.jet_pt, jets)
    bjet_indices = jet_indices[events.jet_btag_quantile[jet_indices] >= BTAG_MIN_QUANTILE]
    n_jets = ak.num(jet_indices, axis=1)
    n_bjets = ak.num(bjet_indices, axis=1)
    lep_type = abs(events.lep_type)
    lep_eta = abs(events.lep_eta)
    lepton_acceptance = (
        ((lep_type == 11) & (lep_eta < 2.47) & outside_crack(lep_eta))
        | ((lep_type == 13) & (lep_eta < 2.5))
    )
    leptons = (events.lep_pt > 10) & lepton_acceptance & events.lep_isTightID & events.lep_isTightIso
    lepton_indices = ranked_indices(events.lep_pt, leptons)
    n_leptons = ak.num(lepton_indices, axis=1)

    has_bjet = diphoton & (n_bjets >= 1)
    hadronic = has_bjet & (n_leptons == 0) & (n_jets >= 3)
    leptonic = has_bjet & (n_leptons >= 1)
    keep = hadronic | leptonic
    masks = {
        "input": np.ones(len(events), dtype=bool),
        "two_quality_photons": has_pair,
        "diphoton_mass_window": in_window,
        "photon_pt_over_mass": diphoton,
        "at_least_one_bjet": has_bjet,
        "hadronic": hadronic,
        "leptonic": leptonic,
        "top_preselection": keep,
        BENCHMARK: ak.any(events.jet_btag_quantile >= BTAG_MIN_QUANTILE, axis=1),
    }
    selected_columns = {
        "m_yy": mass, "pt_yy": pair_pt,
        "selected_photon_indices": photon_indices, "selected_jet_indices": jet_indices,
        "selected_bjet_indices": bjet_indices, "selected_lepton_indices": lepton_indices,
        "n_selected_jets": n_jets, "n_selected_bjets": n_bjets, "n_selected_leptons": n_leptons,
        "selection_channel": ak.Array(np.where(ak.to_numpy(hadronic), "hadronic", "leptonic")),
    }
    selected = ak.zip(
        {**{field: events[field] for field in events.fields}, **selected_columns}, depth_limit=1
    )[keep]
    return selected, masks


def select_file(source, input_dir, destination, cap, batch_size, totals, *, selector=select_batch):
    filename = source["output"]
    if Path(filename).name != filename or Path(filename).suffix != ".parquet":
        raise ValueError(f"Invalid Parquet filename in extraction summary: {filename}")
    read = written = 0
    writer = None
    with pq.ParquetFile(input_dir / filename) as input_file:
        available = input_file.metadata.num_rows
        if available != source["entries_written"] or not available:
            raise ValueError(f"Unexpected Parquet input row count for {filename}: {available}")
        limit = min(available, cap) if cap is not None else available
        try:
            for batch in input_file.iter_batches(batch_size=min(batch_size, limit)):
                events = ak.from_arrow(batch.slice(0, limit - read))
                weights = ak.to_numpy(events.weight_base, allow_missing=False)
                if not np.all(np.isfinite(weights)):
                    raise ValueError(f"Non-finite base weights in {filename}")
                trigger = ak.to_numpy(events.trigP, allow_missing=False)
                selected, masks = selector(events)
                for stage, mask in masks.items():
                    totals[stage].add(ak.to_numpy(mask), weights, trigger)
                table = ak.to_arrow_table(selected, extensionarray=False)
                if writer is None:
                    writer = pq.ParquetWriter(destination, table.schema, compression="zstd")
                if len(selected):
                    writer.write_table(table)
                written += len(selected)
                read += len(events)
                if read == limit:
                    break
        finally:
            if writer is not None:
                writer.close()
    if read != limit or pq.read_metadata(destination).num_rows != written:
        raise ValueError(f"Row count verification failed for {filename}.")
    return {
        "output": filename, "source_file": source["path"],
        "sample_group": source["group"], "process": source["mode"] or "collision",
        "dsid": source["dsid"], "period": source["period"],
        "entries_available": available, "entries_read": read, "entries_selected": written,
    }


def write_table(path, groups, stages):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_group", "process", "stage", *vars(Yield())])
        writer.writeheader()
        for (group, process), yields in sorted(groups.items()):
            for stage in stages:
                writer.writerow({"sample_group": group, "process": process, "stage": stage,
                                 **vars(yields[stage])})
