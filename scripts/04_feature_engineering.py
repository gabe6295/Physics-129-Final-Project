"""Compute the 25 planned BDT features from the validated selection Parquet files."""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
M_W, M_TOP = 80.38, 172.5
SIGMA_W, SIGMA_TOP = 25.0, 35.0
COUNT_FEATURES = ("n_jets", "n_bjets", "n_leptons")
FEATURES = (*COUNT_FEATURES,
            "ht_jets", "met", "ht_bjets", "ht_bjets_fraction",
            "jet1_pt", "jet2_pt", "bjet1_pt", "bjet2_pt", "lepton1_pt", "lepton2_pt",
            "photon1_pt_over_mgg", "photon2_pt_over_mgg", "diphoton_pt_over_mgg", "diphoton_eta",
            "deltaR_bb", "deltaR_min_diphoton_bjet", "deltaR_min_lepton_bjet",
            "best_mjj", "best_mbjj", "lepton_met_mt", "sphericity", "aplanarity")
METADATA = (
    "source_file", "source_entry", "runNumber", "eventNumber", "channelNumber",
    "sample_group", "process", "dsid", "period", "selection_channel",
    "m_yy", "pt_yy", "trigP", "weight_base", "mcWeight",
)
KINEMATICS = (
    "selected_photon_indices", "selected_jet_indices", "selected_bjet_indices",
    "selected_lepton_indices", "met", "met_phi",
    *(f"{obj}_{coord}" for obj in ("jet", "photon") for coord in ("pt", "eta", "phi", "e")),
    "lep_pt", "lep_eta", "lep_phi",
)


def delta_phi(first, second):
    return (first - second + math.pi) % math.tau - math.pi


def delta_r(eta1, phi1, eta2, phi2):
    return math.hypot(eta1 - eta2, delta_phi(phi1, phi2))


def four_vectors(event, collection, indices):
    """Return vectors in (E, px, py, pz) order from the stored energy and coordinates."""
    pt, eta, phi, energy = (
        np.asarray(event[f"{collection}_{field}"], dtype=np.float64)[indices]
        for field in ("pt", "eta", "phi", "e")
    )
    return np.column_stack((energy, pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)))


def invariant_mass(vector):
    energy_sq = vector[0] ** 2
    mass_sq = energy_sq - np.dot(vector[1:], vector[1:])
    # The source kinematics are float32. Permit small negative mass squared from rounding.
    if not math.isfinite(mass_sq) or mass_sq < -8 * np.finfo(np.float32).eps * energy_sq:
        return math.nan
    return math.sqrt(max(mass_sq, 0.0))


def best_top(jet_indices, bjet_indices, vectors):
    """Return both masses from the same minimum-score triplet."""
    by_index = dict(zip(jet_indices, vectors, strict=True))
    light = sorted(by_index.keys() - set(bjet_indices))
    best_score = math.inf
    masses = (math.nan, math.nan)
    # Iterate original index tuples lexicographically to break exact score ties.
    for b in sorted(bjet_indices):
        for j1, j2 in combinations(light, 2):
            dijet = by_index[j1] + by_index[j2]
            mjj = invariant_mass(dijet)
            mbjj = invariant_mass(dijet + by_index[b])
            score = ((mjj - M_W) / SIGMA_W) ** 2 + ((mbjj - M_TOP) / SIGMA_TOP) ** 2
            if score < best_score:
                best_score = score
                masses = (mjj, mbjj)
    return masses


def event_shapes(momentum):
    norm = np.sum(momentum**2)
    if not math.isfinite(norm) or norm <= 0:
        return math.nan, math.nan
    if len(momentum) == 1:
        return 0.0, 0.0
    eigenvalues = np.linalg.eigvalsh(momentum.T @ momentum / norm)
    smallest = 0.0 if len(momentum) == 2 else max(0.0, eigenvalues[0])
    return 1.5 * (smallest + max(0.0, eigenvalues[1])), 1.5 * smallest


def ranked_pt(values, indices, rank):
    return values[indices[rank]] if len(indices) > rank else math.nan


def event_features(event):
    photons = event["selected_photon_indices"]
    jets = event["selected_jet_indices"]
    bjets = event["selected_bjet_indices"]
    leptons = event["selected_lepton_indices"]
    jet_pt, lep_pt = event["jet_pt"], event["lep_pt"]
    jet_eta, jet_phi = event["jet_eta"], event["jet_phi"]
    lep_eta, lep_phi = event["lep_eta"], event["lep_phi"]
    ht = sum(jet_pt[i] for i in jets)
    ht_b = sum(jet_pt[i] for i in bjets)
    met, mass = event["met"], event["m_yy"]

    pair = four_vectors(event, "photon", photons).sum(axis=0)
    pair_pt = math.hypot(pair[1], pair[2])
    photon_pt = event["photon_pt"]
    pair_eta = pair_phi = math.nan
    # Avoid assigning a direction to a transverse momentum consistent with roundoff.
    if pair_pt > 8 * np.finfo(np.float64).eps * sum(photon_pt[i] for i in photons):
        pair_eta = math.asinh(pair[3] / pair_pt)
        pair_phi = math.atan2(pair[2], pair[1])

    vectors = four_vectors(event, "jet", jets)
    mjj, mbjj = best_top(jets, bjets, vectors)
    sphericity, aplanarity = event_shapes(vectors[:, 1:])
    dr_bb = math.nan
    if len(bjets) >= 2:
        b1, b2 = bjets[:2]
        dr_bb = delta_r(jet_eta[b1], jet_phi[b1], jet_eta[b2], jet_phi[b2])
    mt = math.nan
    if leptons:
        leading = leptons[0]
        dphi = delta_phi(lep_phi[leading], event["met_phi"])
        mt = 2 * math.sqrt(lep_pt[leading] * met) * abs(math.sin(dphi / 2))

    return (
        len(jets), len(bjets), len(leptons), ht, met, ht_b, ht_b / ht if ht > 0 else math.nan,
        ranked_pt(jet_pt, jets, 0), ranked_pt(jet_pt, jets, 1),
        ranked_pt(jet_pt, bjets, 0), ranked_pt(jet_pt, bjets, 1),
        ranked_pt(lep_pt, leptons, 0), ranked_pt(lep_pt, leptons, 1),
        (photon_pt[photons[0]] / mass if mass > 0 else math.nan),
        (photon_pt[photons[1]] / mass if mass > 0 else math.nan),
        (pair_pt / mass if mass > 0 else math.nan), pair_eta, dr_bb,
        min((delta_r(pair_eta, pair_phi, jet_eta[b], jet_phi[b]) for b in bjets), default=math.nan),
        min((delta_r(lep_eta[l], lep_phi[l], jet_eta[b], jet_phi[b])
             for l in leptons for b in bjets), default=math.nan),
        mjj, mbjj, mt, sphericity, aplanarity,
    )


def feature_table(batch, metadata, coverage):
    rows = batch.to_pylist()
    feature_values = np.asarray([event_features(row) for row in rows], dtype=np.float64)
    if np.isinf(feature_values).any():
        raise ValueError("Infinite feature value in the selected events.")
    defined = np.isfinite(feature_values)
    for index, row in enumerate(rows):
        key = (row["sample_group"], row["process"], row["selection_channel"])
        if key not in coverage:
            coverage[key] = np.zeros(len(FEATURES) + 1, dtype=np.int64)
        coverage[key][0] += 1
        coverage[key][1:] += defined[index]
    table = pa.Table.from_batches([batch]).select(metadata)
    for index, name in enumerate(FEATURES):
        column_type = pa.int32() if name in COUNT_FEATURES else pa.float64()
        values = feature_values[:, index]
        if name in COUNT_FEATURES:
            values = values.astype(np.int32)
        table = table.append_column(name, pa.array(values, type=column_type, from_pandas=False))
    return table


def write_coverage(path, coverage):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_group", "process", "channel", "feature",
                         "entries", "defined", "undefined", "defined_fraction"))
        for key, counts in sorted(coverage.items()):
            total = int(counts[0])
            for feature, count in zip(FEATURES, counts[1:], strict=True):
                writer.writerow((*key, feature, total, count, total - count, count / total))


def write_features(input_dir, stage, sources, cap, batch_size):
    path = stage / "features.parquet"
    metadata = None
    writer = None
    coverage = {}
    files = []
    try:
        for source in sources:
            name = source["output"]
            print(f"Features: {name}", flush=True)
            with pq.ParquetFile(input_dir / name) as selected:
                available = selected.metadata.num_rows
                if available != source["entries_selected"]:
                    raise ValueError(f"Selection row count differs from summary for {name}.")
                limit = min(available, cap) if cap is not None else available
                schema = selected.schema_arrow
                if metadata is None:
                    metadata = (*METADATA, *(field for field in schema.names
                                             if field.startswith("ScaleFactor_")))
                columns = list(dict.fromkeys((*metadata, *KINEMATICS)))
                missing = set(columns) - set(schema.names)
                if missing:
                    raise ValueError(f"Missing feature inputs in {name}: {', '.join(sorted(missing))}")
                if writer is None:
                    schema_out = pa.schema([schema.field(field) for field in metadata] + [
                        pa.field(field, pa.int32() if field in COUNT_FEATURES else pa.float64())
                        for field in FEATURES
                    ])
                    writer = pq.ParquetWriter(path, schema_out, compression="zstd")
                written = 0
                if limit:
                    for batch in selected.iter_batches(batch_size=min(batch_size, limit), columns=columns):
                        batch = batch.slice(0, limit - written)
                        table = feature_table(batch, metadata, coverage)
                        writer.write_table(table)
                        written += len(table)
                        if written == limit:
                            break
                if written != limit:
                    raise ValueError(f"Read {written} of {limit} requested rows from {name}.")
                files.append({**source, "feature_rows": written})
    finally:
        if writer is not None:
            writer.close()
    if pq.read_metadata(path).num_rows != sum(row["feature_rows"] for row in files):
        raise ValueError("Feature output row count differs from the verified input total.")
    write_coverage(stage / "feature_coverage.csv", coverage)
    return metadata, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/selected_events"))
    parser.add_argument("--output-dir", type=Path, help="New directory for the feature outputs.")
    parser.add_argument("--match", action="append", default=[], help="Select input filenames by substring.")
    parser.add_argument("--max-entries-per-file", type=int, help="Cap the preview per input file.")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    cap = args.max_entries_per_file
    if args.batch_size < 1 or (cap is not None and cap < 1):
        parser.error("Batch size and entry limit must be positive.")
    input_dir = PROJECT_ROOT / args.input_dir
    try:
        selection = json.loads((input_dir / "selection_summary.json").read_text(encoding="utf-8"))
        sources = [row for row in selection["files"]
                   if not args.match or any(term.casefold() in row["output"].casefold() for term in args.match)]
        if not sources:
            raise ValueError("No selected Parquet files match the request.")
        filenames = [row["output"] for row in sources]
        if len(set(filenames)) != len(filenames) or any(
            Path(name).name != name or Path(name).suffix != ".parquet" for name in filenames
        ):
            raise ValueError("Invalid or duplicate Parquet filenames in the selection summary.")
        subset = bool(selection["subset"] or args.match or cap is not None)
        default_name = "features_preview" if subset else "features"
        output = PROJECT_ROOT / (args.output_dir or Path("data/processed") / default_name)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "output"
            stage.mkdir()
            metadata, files = write_features(input_dir, stage, sources, cap, args.batch_size)
            summary = {
                "input_dir": args.input_dir.as_posix(),
                "subset": subset,
                "filename_matches": args.match,
                "max_entries_per_file": cap,
                "target_luminosity_fb_inverse": selection["target_luminosity_fb_inverse"],
                "btag_working_point_percent": selection["btag_working_point_percent"],
                "top_reconstruction_gev": {"m_w": M_W, "m_top": M_TOP,
                                            "sigma_w": SIGMA_W, "sigma_top": SIGMA_TOP},
                "feature_columns": FEATURES,
                "metadata_columns": metadata,
                "undefined_value": "IEEE NaN in floating-point feature columns",
                "rows_written": sum(row["feature_rows"] for row in files),
                "files": files,
            }
            (stage / "feature_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            stage.rename(output)
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"Feature engineering failed: {error}\n")
    print(f"Wrote {summary['rows_written']:,} rows with {len(FEATURES)} features into {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
