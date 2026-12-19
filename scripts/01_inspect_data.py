"""Inventory local ATLAS GamGam ROOT files and probe a bounded set of entries."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MC_NORMALIZATION = ("mcWeight", "xsec", "kfac", "filteff", "sum_of_weights")
EVENT_IDS = ("runNumber", "eventNumber", "lumiBlock", "mcChannelNumber")
PHOTONS = ("photon_pt", "photon_eta", "photon_phi", "photon_e")
PHOTON_QUALITY = ("photon_isTightID", "photon_isTightIso")
JETS = ("jet_pt", "jet_eta", "jet_phi")
BTAG = "jet_btag_quantile"
LEPTON_COLLECTIONS = (("lep",), ("lepton",), ("el", "mu"), ("electron", "muon"))
MET_PAIRS = (("met", "met_phi"), ("met_met", "met_phi"), ("met_et", "met_phi"))


def feature_inputs():
    """Map each proposed feature to alternative sets of candidate branch names."""
    lepton_pt = tuple(tuple(f"{obj}_pt" for obj in group) for group in LEPTON_COLLECTIONS)
    lepton_angles = tuple(
        tuple(f"{obj}_{field}" for obj in group for field in ("pt", "eta", "phi"))
        for group in LEPTON_COLLECTIONS
    )
    jet_pt = (("jet_pt",),)
    bjet_pt = (("jet_pt", BTAG),)
    hadronic_masses = tuple(JETS + (BTAG, energy) for energy in ("jet_e", "jet_m"))
    return {
        "n_jets": jet_pt,
        "n_bjets": bjet_pt,
        "n_leptons": lepton_pt,
        "ht_jets": jet_pt,
        "met": tuple((magnitude,) for magnitude, _ in MET_PAIRS),
        "ht_bjets": bjet_pt,
        "ht_bjets_fraction": bjet_pt,
        "jet1_pt": jet_pt,
        "jet2_pt": jet_pt,
        "bjet1_pt": bjet_pt,
        "bjet2_pt": bjet_pt,
        "lepton1_pt": lepton_pt,
        "lepton2_pt": lepton_pt,
        "photon1_pt_over_mgg": (PHOTONS,),
        "photon2_pt_over_mgg": (PHOTONS,),
        "diphoton_pt_over_mgg": (PHOTONS,),
        "diphoton_eta": (PHOTONS,),
        "deltaR_bb": (JETS + (BTAG,),),
        "deltaR_min_diphoton_bjet": (PHOTONS + JETS + (BTAG,),),
        "deltaR_min_lepton_bjet": tuple(group + JETS + (BTAG,) for group in lepton_angles),
        "best_mjj": hadronic_masses,
        "best_mbjj": hadronic_masses,
        "lepton_met_mt": tuple(
            tuple(name for name in group if not name.endswith("_eta")) + met_pair
            for group in lepton_angles
            for met_pair in MET_PAIRS
        ),
        "sphericity": (JETS,),
        "aplanarity": (JETS,),
    }


def load_manifest(path, match):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = manifest["files"]
    paths = [str((PROJECT_ROOT / row["path"]).resolve()) for row in files]
    if len(paths) != len(set(paths)):
        raise ValueError("Manifest contains duplicate local paths.")
    selected = [row for row in files if match.casefold() in row["name"].casefold()]
    if not selected:
        raise ValueError(f"No manifest filenames match {match!r}.")
    return manifest, selected


def probe_entries(tree, branches, entry_count, ak):
    """Check sample layouts and object alignment without scanning event payloads."""
    if not branches or not entry_count:
        return {}, []
    arrays = tree.arrays(branches, entry_stop=entry_count, library="ak", how=dict)
    preview = {name: {"sample_type": str(ak.type(array))} for name, array in arrays.items()}
    for name in MC_NORMALIZATION:
        if name in arrays:
            preview[name]["values"] = [str(value) for value in ak.to_list(arrays[name])]

    issues = []
    object_prefixes = ("photon", "jet", "lep", "lepton", "el", "mu", "electron", "muon")
    for prefix in object_prefixes:
        pt_name = f"{prefix}_pt"
        if pt_name not in arrays:
            continue
        fields = [name for name in arrays if name.startswith(f"{prefix}_")]
        try:
            reference = ak.to_list(ak.num(arrays[pt_name], axis=1))
        except ValueError:
            issues.append(f"{pt_name} is not an event-level object collection in the probe.")
            continue
        for name in fields:
            try:
                counts = ak.to_list(ak.num(arrays[name], axis=1))
            except ValueError:
                issues.append(f"{name} does not have an object axis in the probe.")
                continue
            if counts != reference:
                issues.append(f"{name} and {pt_name} have different object counts in the probe.")
    return preview, issues


def inspect_file(row, tree_name, sample_entries, candidates, uproot, ak):
    path = PROJECT_ROOT / row["path"]
    period = re.search(r"_(data\d{2}_period[A-Za-z0-9]+)\.", row["name"])
    result = {
        **row,
        "period": period.group(1) if period else "",
        "tree": tree_name,
        "local_bytes": None,
        "entries": None,
        "objects": {},
        "branches": {},
        "probe_entries": 0,
        "probe": {},
        "scale_factor_branches": [],
        "missing_photon_selection_branches": [],
        "missing_mc_normalization_branches": [],
        "status": "ok",
        "issues": [],
    }
    try:
        result["local_bytes"] = path.stat().st_size
        if result["local_bytes"] != row["bytes"]:
            raise ValueError(f"Local size differs from the manifest ({row['bytes']} bytes).")
        with uproot.open(path) as root_file:
            result["objects"] = root_file.classnames(cycle=False)
            if tree_name not in root_file:
                raise ValueError(f"Expected event tree {tree_name!r} is missing.")
            tree = root_file[tree_name]
            if not hasattr(tree, "num_entries") or not hasattr(tree, "typenames"):
                raise ValueError(f"{tree_name!r} is not an event tree.")
            result["branches"] = dict(sorted(tree.typenames().items()))
            result["entries"] = int(tree.num_entries)
            names = set(result["branches"])
            result["scale_factor_branches"] = sorted(
                name for name in names if name.casefold().startswith("scalefactor_")
            )
            result["missing_photon_selection_branches"] = sorted(
                set(PHOTONS + PHOTON_QUALITY) - names
            )
            if row["kind"].casefold() == "mc":
                result["missing_mc_normalization_branches"] = sorted(set(MC_NORMALIZATION) - names)
            requested_entries = min(sample_entries, result["entries"])
            probe_names = sorted(names & candidates)
            result["probe"], result["issues"] = probe_entries(
                tree, probe_names, requested_entries, ak
            )
            if probe_names:
                result["probe_entries"] = requested_entries
    except Exception as error:
        # Preserve diagnostics for this file and continue inventorying the remaining files.
        result["status"] = "error"
        result["issues"].append(f"{type(error).__name__}: {error}")
    return result


def coverage_rows(results, requirements):
    inspected = [row for row in results if row["entries"] is not None]
    for group in sorted({row["group"] for row in results}):
        group_files = [row for row in results if row["group"] == group]
        group_inspected = [row for row in inspected if row["group"] == group]
        for feature, alternatives in requirements.items():
            missing = [
                row["name"] for row in group_inspected
                if not any(set(fields) <= row["branches"].keys() for fields in alternatives)
            ]
            yield {
                "group": group,
                "feature": feature,
                "files_selected": len(group_files),
                "schemas_inspected": len(group_inspected),
                "files_with_candidate_inputs": len(group_inspected) - len(missing),
                "files_missing_candidate_inputs": " | ".join(missing),
                "candidate_branch_sets": " OR ".join(", ".join(fields) for fields in alternatives),
            }


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(metadata_dir, tables_dir, audit, results, requirements):
    metadata_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "root_inventory.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    inventory_columns = (
        "path", "kind", "group", "dsid", "mode", "period", "record", "bytes", "local_bytes",
        "checksum", "tree", "entries", "branch_count", "probe_entries", "status",
        "missing_photon_selection_branches", "missing_mc_normalization_branches", "issues",
    )
    write_csv(
        tables_dir / "root_file_inventory.csv", inventory_columns,
        (
            {
                **row,
                "branch_count": len(row["branches"]) if row["entries"] is not None else None,
                **{
                    field: " | ".join(row[field])
                    for field in ("missing_photon_selection_branches",
                                  "missing_mc_normalization_branches", "issues")
                },
            }
            for row in results
        ),
    )
    write_csv(
        tables_dir / "root_branch_coverage.csv", ("path", "group", "branch", "root_type"),
        (
            {"path": row["path"], "group": row["group"], "branch": name, "root_type": typename}
            for row in results
            for name, typename in row["branches"].items()
        ),
    )
    write_csv(
        tables_dir / "root_feature_coverage.csv",
        (
            "group", "feature", "files_selected", "schemas_inspected", "files_with_candidate_inputs",
            "files_missing_candidate_inputs", "candidate_branch_sets",
        ),
        coverage_rows(results, requirements),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/metadata/atlas_gamgam_manifest.json"))
    parser.add_argument("--tree", default="analysis", help="Event tree (default: analysis).")
    parser.add_argument("--sample-entries", type=int, default=5,
                        help="Maximum entries probed per file (default: 5, use 0 for metadata only).")
    parser.add_argument("--match", default="", help="Inspect filenames containing this text.")
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/metadata"))
    parser.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    if args.sample_entries < 0:
        parser.error("--sample-entries must be nonnegative.")
    if args.match and (args.metadata_dir == Path("data/metadata") or
                       args.tables_dir == Path("results/tables")):
        parser.error("--match requires separate --metadata-dir and --tables-dir for subset outputs.")

    try:
        import awkward as ak
        import uproot
    except ImportError as error:
        parser.exit(2, f"{error}\nInstall dependencies with: python -m pip install uproot awkward\n")

    manifest_path = PROJECT_ROOT / args.manifest
    try:
        manifest, files = load_manifest(manifest_path, args.match)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Unable to read {manifest_path}: {error}\n")

    requirements = feature_inputs()
    candidates = set(PHOTONS + PHOTON_QUALITY + EVENT_IDS + MC_NORMALIZATION)
    candidates.update(
        name for alternatives in requirements.values() for fields in alternatives for name in fields
    )
    results = []
    for index, row in enumerate(files, start=1):
        result = inspect_file(row, args.tree, args.sample_entries, candidates, uproot, ak)
        results.append(result)
        print(f"[{index}/{len(files)}] {row['name']} | {result['status']} | "
              f"entries={result['entries']}", flush=True)
        for issue in result["issues"]:
            print(f"  {issue}", file=sys.stderr, flush=True)

    failed = sum(row["status"] == "error" for row in results)
    audit = {
        "manifest": args.manifest.as_posix(),
        "release": manifest.get("release", ""),
        "tree": args.tree,
        "filename_match": args.match,
        "sample_entries_per_file": args.sample_entries,
        "files_selected": len(files),
        "files_with_errors": failed,
        "software": {"python": sys.version.split()[0], "uproot": uproot.__version__,
                     "awkward": ak.__version__},
        "notes": [
            "Course notebook physics129_hyy_original.ipynb documents GeV for momenta and energies.",
            "File sizes are checked locally. Checksums are copied from the verified download manifest.",
            "Feature coverage checks candidate branch names. Selection definitions, calibration, "
            "and event-level feature feasibility require further validation.",
            "MC normalization previews show individual sampled branch values.",
        ],
        "files": results,
    }
    metadata_dir = PROJECT_ROOT / args.metadata_dir
    tables_dir = PROJECT_ROOT / args.tables_dir
    write_reports(metadata_dir, tables_dir, audit, results, requirements)
    print(f"Wrote inventory to {metadata_dir / 'root_inventory.json'} and three CSVs to {tables_dir}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
