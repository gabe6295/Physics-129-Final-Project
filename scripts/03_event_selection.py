"""Apply the provisional diphoton and top preselection to collision data and nominal MC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from event_selection_common import (
    BENCHMARK, BTAG_MIN_QUANTILE, BTAG_WORKING_POINT, PROJECT_ROOT, STAGES, Yield,
    select_file, write_table,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/events"))
    parser.add_argument("--output-dir", type=Path, help="New directory for selected files and tables.")
    parser.add_argument("--match", action="append", default=[], help="Select eligible filenames by substring.")
    parser.add_argument("--max-entries-per-file", type=int, help="Limit the preview per source.")
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--btag-wp", type=int, choices=(BTAG_WORKING_POINT,),
                        default=BTAG_WORKING_POINT, help="The course working point is fixed at 70%.")
    args = parser.parse_args()
    cap = args.max_entries_per_file
    if args.batch_size < 1 or (cap is not None and cap < 1):
        parser.error("Batch size and entry limit must be positive.")
    input_dir = PROJECT_ROOT / args.input_dir

    try:
        extraction = json.loads((input_dir / "run_summary.json").read_text(encoding="utf-8"))
        sources = [
            row for row in extraction["files"]
            if row["group"] in {"data", "nominal-mc"}
            and (not args.match or any(term.casefold() in row["output"].casefold() for term in args.match))
        ]
        if not sources:
            raise ValueError("No collision or nominal MC files match the request.")
        if len({row["output"].casefold() for row in sources}) != len(sources):
            raise ValueError("Duplicate input filenames in the extraction summary.")
        if any(row["duplicate_event_key_rows"] for row in sources):
            raise ValueError("Resolve repeated event keys in selected inputs before running selection.")
        subset = bool(extraction["subset"] or args.match or cap is not None)
        name = "selected_events_preview" if subset else "selected_events"
        output = PROJECT_ROOT / (args.output_dir or Path("data/processed") / name)
        if output.exists():
            raise FileExistsError(f"Output already exists. Use a new --output-dir: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        totals = {}
        files = []
        with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
            stage = Path(temporary) / "selection"
            stage.mkdir()
            for index, source in enumerate(sources, start=1):
                group = source["group"]
                process = "collision" if group == "data" else source["mode"]
                key = (group, process)
                if key not in totals:
                    totals[key] = {step: Yield() for step in (*STAGES, BENCHMARK)}
                print(f"[{index}/{len(sources)}] {source['output']}", flush=True)
                try:
                    files.append(select_file(
                        source, input_dir, stage / source["output"], cap,
                        args.batch_size, totals[key],
                    ))
                except Exception as error:
                    raise ValueError(f"{source['output']}: {error}") from error
            write_table(stage / "cutflow.csv", totals, STAGES)
            write_table(stage / "btag_70_benchmark.csv", totals, ("input", BENCHMARK))
            summary = {
                "input_dir": args.input_dir.as_posix(),
                "subset": subset,
                "filename_matches": args.match,
                "max_entries_per_file": cap,
                "target_luminosity_fb_inverse": extraction["target_luminosity_fb_inverse"],
                "btag_working_point_percent": BTAG_WORKING_POINT,
                "btag_min_quantile": BTAG_MIN_QUANTILE,
                "selection": {
                    "photons": "Tight ID and isolation, pT > 25 GeV, |eta| < 2.37, excluding 1.37 < |eta| < 1.52",
                    "pair": "Two highest-pT quality photons, 105 < m_yy < 160 GeV, leading and subleading "
                            "pT > 0.35 and 0.25 times m_yy",
                    "jets": "Stored small-R jets with pT > 20 GeV and |eta| < 2.5",
                    "leptons": "Tight ID and isolation, pT > 10 GeV. Electrons |eta| < 2.47 outside the crack, "
                               "muons |eta| < 2.5",
                    "hadronic": "At least one selected b jet, zero selected leptons, at least three selected jets",
                    "leptonic": "At least one selected b jet and at least one selected lepton",
                    "trigP": "Diagnostic only",
                    "overlap_and_jvt": "Use stored object collections without additional overlap-removal or JVT cuts",
                    "benchmark": "Any stored jet with quantile >= 4, independently of the analysis cuts",
                    "weights": "Signed base weights at the extraction luminosity, with detector factors kept separate",
                },
                "entries_read": sum(row["entries_read"] for row in files),
                "entries_selected": sum(row["entries_selected"] for row in files),
                "files": files,
            }
            (stage / "selection_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            if output.exists():
                raise FileExistsError(f"Output already exists: {output}")
            stage.rename(output)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Selection failed: {error}\n")
    print(f"Selected {summary['entries_selected']:,} of {summary['entries_read']:,} events into {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
