"""Extract reconstructed GamGam events and signed base weights into Parquet."""

from __future__ import annotations

import argparse
from contextlib import closing
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLLECTIONS = {
    "photon": (
        "pt", "eta", "phi", "e", "isLooseID", "isLooseIso", "isTightID", "isTightIso",
        "ptcone20", "topoetcone40",
    ),
    "jet": ("pt", "eta", "phi", "e", "jvt", "btag_quantile"),
    "lep": (
        "pt", "eta", "phi", "e", "type", "charge", "isLooseID", "isMediumID", "isTightID",
        "isLooseIso", "isTightIso", "isTrigMatched", "d0", "d0sig", "z0",
        "ptvarcone30", "topoetcone20",
    ),
}
NORMALIZATION = ("xsec", "kfac", "filteff", "sum_of_weights")
WEIGHT_INPUTS = ("mcWeight", *NORMALIZATION, "num_events", "sum_of_weights_squared")
SCALE_FACTORS = (
    "ScaleFactor_BTAG", "ScaleFactor_DiTauTRIGGER", "ScaleFactor_ELE",
    "ScaleFactor_ElTRIGGER", "ScaleFactor_FTAG", "ScaleFactor_JVT",
    "ScaleFactor_LepTRIGGER", "ScaleFactor_MLTRIGGER", "ScaleFactor_MUON",
    "ScaleFactor_MuTRIGGER", "ScaleFactor_PHOTON", "ScaleFactor_PILEUP",
    "ScaleFactor_TAU", "ScaleFactor_TauTRIGGER",
)
BRANCHES = (
    "runNumber", "eventNumber", "channelNumber",
    "met", "met_phi", "met_mpx", "met_mpy", "sig_ph", "n_sig_ph", "TriggerMatch_DILEPTON",
    "trigDE", "trigDM", "trigDT", "trigE", "trigM", "trigMET", "trigML", "trigP", "trigT",
    "jet_pt_jer1", "jet_pt_jer2",
    *WEIGHT_INPUTS, *SCALE_FACTORS,
    *(f"{name}_{field}" for name, fields in COLLECTIONS.items() for field in ("n", *fields)),
)
# The course b-jet notebook identifies these three samples as missing H -> gamma gamma BR.
ADDITIONAL_DIPHOTON_BR = {"500554": 0.00227, "500555": 0.00227, "506813": 0.00227}


def choose_sources(manifest, matches):
    sources = manifest["files"]
    selected = [
        source for source in sources
        if not matches or any(term.casefold() in source["name"].casefold() for term in matches)
    ]
    if not selected:
        raise ValueError("No ROOT files match the requested manifest selection.")
    names = set()
    paths = set()
    for source in selected:
        path = (PROJECT_ROOT / source["path"]).resolve()
        name = Path(source["name"])
        if path.name != name.name or path.suffix.lower() != ".root":
            raise ValueError(f"Manifest filename does not match its ROOT path: {path}")
        if path in paths or name.stem.casefold() in names:
            raise ValueError(f"Duplicate manifest path or output name: {path}")
        paths.add(path)
        names.add(name.stem.casefold())
        expected_kind = {"data": "data", "nominal-mc": "mc", "alt-mc": "mc"}
        if expected_kind.get(source["group"]) != source["kind"].lower():
            raise ValueError(f"Inconsistent sample kind and group for {path.name}")
        if source["kind"].lower() == "mc" and not str(source["dsid"]).isdigit():
            raise ValueError(f"Missing numeric MC DSID for {path.name}")
    return selected


def validate_collections(events):
    for name, fields in COLLECTIONS.items():
        counts = ak.num(events[f"{name}_pt"], axis=1)
        if not ak.all(counts == events[f"{name}_n"]):
            raise ValueError(f"{name}_n differs from the per-event {name}_pt length.")
        for field in fields:
            branch = f"{name}_{field}"
            if not ak.all(ak.num(events[branch], axis=1) == counts):
                raise ValueError(f"Misaligned reconstructed object array: {branch}")
        for field in ("pt", "eta", "phi", "e"):
            branch = f"{name}_{field}"
            if not ak.all(np.isfinite(events[branch])):
                raise ValueError(f"Non-finite reconstructed kinematics in {branch}")
    for branch in ("met", "met_phi", "met_mpx", "met_mpy"):
        if not ak.all(np.isfinite(events[branch])):
            raise ValueError(f"Non-finite missing-momentum input in {branch}")


def leading_diphoton(events):
    """Use the two highest-pT stored photons before photon quality selection."""
    order = ak.argsort(events["photon_pt"], axis=1, ascending=False, stable=True)[:, :2]
    pt, eta, phi, energy = (
        ak.values_astype(events[f"photon_{field}"][order], np.float64)
        for field in ("pt", "eta", "phi", "e")
    )
    px = ak.sum(pt * np.cos(phi), axis=1)
    py = ak.sum(pt * np.sin(phi), axis=1)
    pz = ak.sum(pt * np.sinh(eta), axis=1)
    energy_sq = ak.sum(energy, axis=1) ** 2
    mass_sq = energy_sq - px**2 - py**2 - pz**2
    has_pair = ak.num(pt, axis=1) == 2
    # Photon branches are float32. Allow tiny negative mass squared from rounding.
    valid_mass = np.isfinite(mass_sq) & (mass_sq >= -8 * np.finfo(np.float32).eps * energy_sq)
    mass = ak.mask(np.sqrt(np.maximum(mass_sq, 0.0)), has_pair & valid_mass)
    pair_pt = ak.mask(np.hypot(px, py), has_pair)
    return mass, pair_pt


def normalization_recipe(source):
    if source["group"] == "data":
        return "unit_data", None
    if source["group"] == "nominal-mc":
        return "course_nominal", 1.0
    if source["dsid"] in ADDITIONAL_DIPHOTON_BR:
        return "course_alternative_with_extra_diphoton_br", ADDITIONAL_DIPHOTON_BR[source["dsid"]]
    return "alternative_pending_review", None


def base_weights(events, constants, recipe, extra_br, lumi_pb):
    size = len(events["eventNumber"])
    if recipe == "unit_data":
        return ak.mask(np.ones(size, dtype=np.float64), np.ones(size, dtype=bool))

    generator = ak.to_numpy(events["mcWeight"]).astype(np.float64)
    if not np.all(np.isfinite(generator)):
        raise ValueError("Non-finite generator weight in mcWeight.")
    for field in NORMALIZATION:
        values = ak.to_numpy(events[field])
        reference = constants.setdefault(field, float(values[0]))
        if not np.isfinite(reference) or reference <= 0 or not np.all(values == reference):
            raise ValueError(f"{field} must be finite, positive, and constant within the MC file.")
    if extra_br is None:
        return ak.mask(np.zeros(size, dtype=np.float64), np.zeros(size, dtype=bool))

    factor = (lumi_pb * constants["xsec"] * constants["kfac"] * constants["filteff"]
              * extra_br / constants["sum_of_weights"])
    weights = generator * factor
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(weights**2)):
        raise ValueError("Non-finite base weight or squared base weight.")
    return ak.mask(weights, np.ones(size, dtype=bool))


def count_duplicate_keys(database, events, scope):
    # SQLite integers are signed. Reinterpret uint64 bijectively for the audit only.
    event_ids = ak.to_numpy(events["eventNumber"]).astype(np.uint64, copy=False).view(np.int64)
    runs = ak.to_numpy(events["runNumber"])
    before = database.total_changes
    database.executemany(
        "INSERT OR IGNORE INTO event_keys VALUES (?, ?, ?)",
        ((scope, int(run), int(event)) for run, event in zip(runs, event_ids, strict=True)),
    )
    return len(event_ids) - (database.total_changes - before)


def process_file(source, output, tree_name, entry_cap, chunk_size, lumi_pb, database):
    path = PROJECT_ROOT / source["path"]
    if path.stat().st_size != source["bytes"]:
        raise ValueError(f"File size differs from the manifest: {source['path']}")
    destination = output / f"{path.stem}.parquet"
    recipe, extra_br = normalization_recipe(source)
    dsid = int(source["dsid"]) if source["kind"].lower() == "mc" else None
    if dsid is not None and dsid <= 0:
        raise ValueError("MC DSID must be positive.")
    period_match = re.search(r"_(data\d{2}_period[A-Za-z0-9]+)\.", path.name)
    period = period_match.group(1) if period_match else ""
    constants = {}
    generated_sum = base_sum = base_sum_sq = 0.0
    negatives = zeros = duplicates = missing_mass = written = 0
    has_base_weight = recipe != "alternative_pending_review"

    with uproot.open(path) as root_file:
        tree = root_file[tree_name]
        missing = sorted(set(BRANCHES) - set(tree.keys()))
        if missing:
            raise ValueError(f"Required reconstructed or weight branches missing: {', '.join(missing)}")
        available = int(tree.num_entries)
        entry_stop = min(available, entry_cap) if entry_cap is not None else available
        if entry_stop == 0:
            raise ValueError("The selected event tree is empty.")
        writer = None
        try:
            for events, report in tree.iterate(
                BRANCHES, entry_stop=entry_stop, step_size=chunk_size,
                library="ak", how=dict, report=True,
            ):
                start = report.tree_entry_start
                size = len(events["eventNumber"])
                if start != written or size != report.tree_entry_stop - start:
                    raise ValueError(f"Discontinuous ROOT entry range starting at {start}.")
                validate_collections(events)
                if dsid is not None and not ak.all(events["channelNumber"] == dsid):
                    raise ValueError(f"ROOT channelNumber differs from manifest DSID {dsid}.")
                weights = base_weights(events, constants, recipe, extra_br, lumi_pb)
                if dsid is not None:
                    generator = ak.to_numpy(events["mcWeight"]).astype(np.float64)
                    generated_sum += float(np.sum(generator, dtype=np.float64))
                    negatives += int(np.count_nonzero(generator < 0))
                    zeros += int(np.count_nonzero(generator == 0))
                if has_base_weight:
                    numeric = ak.to_numpy(weights)
                    base_sum += float(np.sum(numeric, dtype=np.float64))
                    base_sum_sq += float(np.sum(numeric**2, dtype=np.float64))
                duplicates += count_duplicate_keys(database, events, dsid or 0)
                mass, pair_pt = leading_diphoton(events)
                missing_mass += int(ak.sum(ak.is_none(mass)))
                # Harmonize known float32 collision placeholders with float64 MC constants.
                for field in WEIGHT_INPUTS:
                    events[field] = ak.values_astype(events[field], np.float64)
                events.update(
                    source_file=[source["path"]] * size,
                    source_entry=np.arange(start, start + size, dtype=np.int64),
                    sample_group=[source["group"]] * size,
                    process=[source["mode"] or ("collision" if dsid is None else "")] * size,
                    dsid=ak.mask(np.full(size, dsid or 0, dtype=np.int32),
                                 np.full(size, dsid is not None, dtype=bool)),
                    period=[period] * size,
                    weight_base=weights,
                    m_yy_leading=mass,
                    pt_yy_leading=pair_pt,
                )
                table = ak.to_arrow_table(ak.zip(events, depth_limit=1), extensionarray=False)
                if writer is None:
                    writer = pq.ParquetWriter(destination, table.schema, compression="zstd")
                writer.write_table(table)
                written += size
        finally:
            if writer is not None:
                writer.close()
    if written != entry_stop or pq.read_metadata(destination).num_rows != written:
        raise ValueError(f"Written event count does not match the requested entry range for {path.name}.")
    database.commit()
    return {
        **source,
        "output": destination.name,
        "period": period,
        "entries_available": available,
        "entries_written": written,
        "duplicate_event_key_rows": duplicates,
        "missing_leading_diphoton_mass_rows": missing_mass,
        "weight_recipe": recipe,
        "additional_diphoton_br_multiplier": extra_br,
        "normalization_constants": constants,
        "negative_mc_weights": negatives,
        "zero_mc_weights": zeros,
        "sum_mcWeight_written": generated_sum if dsid is not None else None,
        "sum_weight_base_written": base_sum if has_base_weight else None,
        "sum_weight_base_squared_written": base_sum_sq if has_base_weight else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/atlas_gamgam_manifest.json"))
    parser.add_argument("--tree", default="analysis")
    parser.add_argument("--match", action="append", default=[],
                        help="Filename substring; repeat to select multiple files or groups.")
    parser.add_argument("--max-entries-per-file", type=int,
                        help="Limit each selected source to its first N entries.")
    parser.add_argument("--chunk-size", type=int, default=50_000, help="ROOT entries per chunk.")
    parser.add_argument("--lumi-fb", type=float, default=36.1, help="Target luminosity in inverse fb.")
    parser.add_argument("--output-dir", type=Path,
                        help="New dataset directory. Defaults to data/processed/events or "
                             "data/processed/events_preview for a subset.")
    args = parser.parse_args()
    if args.chunk_size <= 0 or (args.max_entries_per_file is not None and args.max_entries_per_file <= 0):
        parser.error("Chunk size and any entry limit must be positive.")
    if not math.isfinite(args.lumi_fb * 1000) or args.lumi_fb <= 0:
        parser.error("--lumi-fb must be finite and positive.")

    subset = bool(args.match) or args.max_entries_per_file is not None
    default_output = "events_preview" if subset else "events"
    output = PROJECT_ROOT / (args.output_dir or Path("data/processed") / default_output)
    manifest_path = PROJECT_ROOT / args.manifest
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = choose_sources(manifest, args.match)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "parquet"
            stage.mkdir()
            summaries = []
            with closing(sqlite3.connect(Path(temporary) / "event_keys.sqlite")) as database:
                database.execute(
                    "CREATE TABLE event_keys (scope INTEGER, run INTEGER, event INTEGER, "
                    "PRIMARY KEY (scope, run, event)) WITHOUT ROWID"
                )
                for index, source in enumerate(sources, start=1):
                    print(f"[{index}/{len(sources)}] {source['name']}", flush=True)
                    try:
                        result = process_file(
                            source, stage, args.tree, args.max_entries_per_file, args.chunk_size,
                            args.lumi_fb * 1000, database,
                        )
                    except Exception as error:
                        raise ValueError(f"{source['path']}: {error}") from error
                    summaries.append(result)
            summary = {
                "manifest": args.manifest.as_posix(),
                "release": manifest.get("release", ""),
                "tree": args.tree,
                "subset": subset,
                "filename_matches": args.match,
                "max_entries_per_file": args.max_entries_per_file,
                "chunk_size": args.chunk_size,
                "target_luminosity_fb_inverse": args.lumi_fb,
                "software": {package: version(package) for package in ("uproot", "awkward", "numpy", "pyarrow")},
                "entries_written": sum(row["entries_written"] for row in summaries),
                "duplicate_event_key_rows": sum(row["duplicate_event_key_rows"] for row in summaries),
                "notes": [
                    "Kinematics, masses and energies use GeV and azimuth uses radians.",
                    "m_yy_leading and pt_yy_leading use the pT-leading stored photon pair before "
                    "quality and acceptance cuts.",
                    "The audit counts repeated keys across the run within data (run, event) or "
                    "within each MC DSID (run, event). Every source row is preserved.",
                    "The base weight uses full generated-sample normalization and excludes "
                    "detector scale factors. Unreviewed alternative base weights are null.",
                    "Subset weight sums describe only the written entries.",
                ],
                "files": summaries,
            }
            (stage / "run_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            stage.rename(output)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.exit(1, f"Processing failed: {error}\n")
    print(f"Wrote {summary['entries_written']:,} events to {output}")
    if summary["duplicate_event_key_rows"]:
        print(f"Repeated event-key rows preserved: {summary['duplicate_event_key_rows']:,}. "
              "Review run_summary.json before using these events.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
