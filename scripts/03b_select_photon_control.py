"""Select the disjoint one-tight, both-loose-ID collision control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from event_selection_common import (
    BTAG_MIN_QUANTILE, BTAG_WORKING_POINT, PROJECT_ROOT, Yield, accepted_photons,
    ranked_indices, select_batch, select_file, tight_isolated_photons, write_table,
)


PROCESS = "continuum_control"
DOUBLE_FAIL_PROCESS = "continuum_double_fail"
BLIND_LOW, BLIND_HIGH = 120.0, 130.0
SHARED_STAGES = (
    "diphoton_mass_window", "photon_pt_over_mass", "at_least_one_bjet",
    "hadronic", "leptonic", "top_preselection",
)
STAGES = (
    "input", "stored_btag", "one_tight_both_loose_id", *SHARED_STAGES,
    "lower_sideband", "upper_sideband", "hadronic_sidebands", "leptonic_sidebands", "control_sidebands",
)


def control_pairs(events, *, double_fail=False):
    """Return the two leading accepted photons and the event-level control mask."""
    accepted = accepted_photons(events)
    tight = tight_isolated_photons(events)
    pair = ranked_indices(events.photon_pt, accepted)[:, :2]
    required = 0 if double_fail else 1
    eligible = (
        (ak.num(pair, axis=1) == 2)
        & (ak.sum(accepted & tight, axis=1) == required)
        & (ak.sum(tight[pair], axis=1) == required)
        & ak.all(events.photon_isLooseID[pair], axis=1)
    )
    return pair, eligible


def select_control_batch(events, *, full_mass_control=False, double_fail=False):
    # An early stored-jet tag is a necessary condition for the shared selected-jet tag.
    tagged = ak.to_numpy(
        ak.any(events.jet_btag_quantile >= BTAG_MIN_QUANTILE, axis=1), allow_missing=False
    )
    tagged_events = events[tagged]
    pair, eligible = control_pairs(tagged_events, double_fail=double_fail)
    eligible = ak.to_numpy(eligible, allow_missing=False)
    positions = np.flatnonzero(tagged)[eligible]
    selected, common = select_batch(tagged_events[eligible], pair[eligible])
    passing = positions[ak.to_numpy(common["top_preselection"])]
    lower = ak.to_numpy(selected.m_yy < BLIND_LOW, allow_missing=False)
    upper = ak.to_numpy(selected.m_yy >= BLIND_HIGH, allow_missing=False)
    sideband = lower | upper

    masks = {name: np.zeros(len(events), dtype=bool) for name in STAGES}
    masks["input"][:] = True
    masks["stored_btag"] = tagged
    masks["one_tight_both_loose_id"][positions] = True
    if double_fail:
        masks["zero_tight_both_loose_id"] = masks.pop("one_tight_both_loose_id")
    for name in SHARED_STAGES:
        masks[name][positions] = ak.to_numpy(common[name])
    masks["lower_sideband"][passing] = lower
    masks["upper_sideband"][passing] = upper
    masks["control_sidebands"][passing] = sideband
    for channel in ("hadronic", "leptonic"):
        masks[f"{channel}_sidebands"][passing] = sideband & ak.to_numpy(
            selected.selection_channel == channel
        )
    if not full_mass_control:
        selected = selected[sideband]
    # A typed empty slice also supplies the schema when a preview selects zero rows.
    label = DOUBLE_FAIL_PROCESS if double_fail else PROCESS
    process = ak.Array([label] * max(1, len(selected)))[:len(selected)]
    return ak.with_field(selected, process, "process")[selected.fields], masks


def load_tight_keys(tight_dir, sources):
    summary = json.loads((tight_dir / "selection_summary.json").read_text(encoding="utf-8"))
    if summary["subset"] or summary["btag_working_point_percent"] != BTAG_WORKING_POINT:
        raise ValueError("Use the full tight selection at the course b-tag working point for the overlap check.")
    references = [row for row in summary["files"] if row["sample_group"] == "data"]
    source_counts = {row["source_file"]: row["entries_read"] for row in references}
    if any(source_counts.get(row["path"]) != row["entries_written"] for row in sources):
        raise ValueError("The tight selection does not cover the requested collision inputs.")
    keys = set()
    rows_read = 0
    for row in references:
        filename = row["output"]
        if Path(filename).name != filename or Path(filename).suffix != ".parquet":
            raise ValueError(f"Invalid tight selection filename: {filename}")
        with pq.ParquetFile(tight_dir / filename) as source:
            events = source.read(columns=["runNumber", "eventNumber"])
        if len(events) != row["entries_selected"]:
            raise ValueError(f"Tight selection row count disagrees with the summary for {filename}.")
        keys.update(zip(events["runNumber"].to_pylist(), events["eventNumber"].to_pylist(), strict=True))
        rows_read += len(events)
    if rows_read != len(keys):
        raise ValueError("Repeated event keys in the tight collision selection.")
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/events"))
    parser.add_argument("--tight-dir", type=Path, default=Path("data/processed/selected_events"))
    parser.add_argument("--output-dir", type=Path, help="New directory for control events and tables.")
    parser.add_argument("--match", action="append", default=[], help="Select collision filenames by substring.")
    parser.add_argument("--max-entries-per-file", type=int, help="Limit the preview per input file.")
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--full-mass-control", action="store_true",
                        help="Include the disjoint control's 120–130 GeV events for continuum validation.")
    parser.add_argument("--zero-tight-control", action="store_true",
                        help="Use a second control where neither photon is tight-isolated.")
    args = parser.parse_args()
    cap = args.max_entries_per_file
    if args.batch_size < 1 or (cap is not None and cap < 1):
        parser.error("Batch size and entry limit must be positive.")
    if args.zero_tight_control and not args.full_mass_control:
        parser.error("The zero-tight control is for full-mass validation. Use --full-mass-control.")
    process = DOUBLE_FAIL_PROCESS if args.zero_tight_control else PROCESS
    stages = tuple("zero_tight_both_loose_id" if args.zero_tight_control and name == "one_tight_both_loose_id"
                   else name for name in STAGES)
    input_dir, tight_dir = PROJECT_ROOT / args.input_dir, PROJECT_ROOT / args.tight_dir
    try:
        extraction = json.loads((input_dir / "run_summary.json").read_text(encoding="utf-8"))
        sources = [
            row for row in extraction["files"]
            if row["group"] == "data"
            and (not args.match or any(term.casefold() in row["output"].casefold() for term in args.match))
        ]
        if not sources:
            raise ValueError("No collision files match the request.")
        if len({row["output"].casefold() for row in sources}) != len(sources):
            raise ValueError("Duplicate input filenames in the extraction summary.")
        subset = bool(extraction["subset"] or args.match or cap is not None)
        default_name = "photon_control_full_mass_events" if args.full_mass_control else "photon_control_events"
        if args.zero_tight_control:
            default_name = "photon_double_fail_full_mass_events"
        if subset:
            default_name += "_preview"
        output = PROJECT_ROOT / (args.output_dir or Path("data/processed") / default_name)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")

        tight_keys = load_tight_keys(tight_dir, sources)
        control_keys = set()

        def checked_selection(events):
            selected, masks = select_control_batch(events, full_mass_control=args.full_mass_control,
                                                   double_fail=args.zero_tight_control)
            for key in zip(ak.to_list(selected.runNumber), ak.to_list(selected.eventNumber), strict=True):
                if key in tight_keys:
                    raise ValueError(f"Control event overlaps the tight selection: {key}")
                if key in control_keys:
                    raise ValueError(f"Repeated control event key: {key}")
                control_keys.add(key)
            return selected, masks

        output.parent.mkdir(parents=True, exist_ok=True)
        totals = {name: Yield() for name in stages}
        files = []
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "selection"
            stage.mkdir()
            for index, source in enumerate(sources, start=1):
                print(f"[{index}/{len(sources)}] {source['output']}", flush=True)
                try:
                    row = select_file(source, input_dir, stage / source["output"], cap,
                                      args.batch_size, totals, selector=checked_selection)
                except Exception as error:
                    raise ValueError(f"{source['output']}: {error}") from error
                files.append({**row, "process": process})
            write_table(stage / "cutflow.csv", {("data", process): totals}, stages)
            summary = {
                "input_dir": args.input_dir.as_posix(),
                "tight_reference_dir": args.tight_dir.as_posix(),
                "subset": subset,
                "filename_matches": args.match,
                "max_entries_per_file": cap,
                "target_luminosity_fb_inverse": extraction["target_luminosity_fb_inverse"],
                "btag_working_point_percent": BTAG_WORKING_POINT,
                "btag_min_quantile": BTAG_MIN_QUANTILE,
                "selection": {
                    "region": process,
                    "photons": ("Rank accepted photons by pT and require two loose-ID photons in the leading pair. "
                                "Veto any tight-isolated photon in the accepted collection."
                                if args.zero_tight_control else
                                "Rank accepted photons by pT. Require exactly one tight-isolated photon "
                                "and two loose-ID photons in the leading pair. "
                                "Veto two tight-isolated photons anywhere in the accepted collection."),
                    "mass_sidebands_gev": [[105, BLIND_LOW], [BLIND_HIGH, 160]],
                    "excluded_mass_interval_gev": None if args.full_mass_control else "[120, 130)",
                    "trigP": "Diagnostic only",
                    "shared_cuts": "Same diphoton kinematics and top preselection as script 03",
                },
                "entries_read": sum(row["entries_read"] for row in files),
                "entries_selected": sum(row["entries_selected"] for row in files),
                "control_peak_entries_selected": (
                    sum(row["entries_selected"] for row in files) - totals["control_sidebands"].entries
                    if args.full_mass_control else 0
                ),
                "tight_event_keys_checked": len(tight_keys),
                "control_tight_overlap": len(control_keys & tight_keys),
                "files": files,
            }
            if summary["entries_selected"] != len(control_keys):
                raise ValueError("Control row count differs from the audited event-key count.")
            (stage / "selection_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            stage.rename(output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Photon control selection failed: {error}\n")
    print(f"Selected {summary['entries_selected']:,} control events into {output}. "
          f"Zero overlap with {summary['tight_event_keys_checked']:,} tight collision events.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
