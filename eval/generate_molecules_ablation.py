from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import sys

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_molecules as generation


def parse_args(argv=None):
    parser = generation.build_parser()
    parser.description = "Inference ablations with a fixed checkpoint."
    parser.set_defaults(output_dir=ROOT / "output" / "eval")
    parser.add_argument("--group-size", type=int,
                        help="Members per group; otherwise use the checkpoint range.")
    parser.add_argument("--group-context", choices=("on", "off"), default="on",
                        help="off disables pooled context but retains all members; inference only.")
    parser.add_argument("--exclude-state-types", nargs="+",
                        choices=generation.STATE_POOL_TYPES, default=[],
                        help="Pool only: exclude sources without refill; pool size may shrink.")
    parser.add_argument("--state-ablation", choices=("all", "full", *generation.STATE_POOL_TYPES),
                        help="Pool only: one condition or all six; default group size 4, no refill.")
    args = parser.parse_args(argv)
    if args.state_ablation is not None:
        if args.init_mode != "pool":
            parser.error("--state-ablation requires --init-mode pool")
        if args.exclude_state_types or args.no_group_inference or args.group_context != "on":
            parser.error("--state-ablation requires group context and cannot combine with other source exclusions or --no-group-inference")
        args.group_inference = True
        if args.group_size is None:
            args.group_size = 4
    return generation.validate_args(args, parser)


def _generate(args):
    return generation.run_generation(
        args, group_size=args.group_size, group_context=args.group_context == "on",
        exclude_state_types=tuple(args.exclude_state_types), evaluation_entry=True,
    )


def _export_final_molecules(manifest, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "gen_smi.csv").open("w", newline="", encoding="utf-8") as handle, \
            Chem.SDWriter(str(output_dir / "gen_smi.sdf")) as sdf:
        writer = csv.writer(handle)
        writer.writerow(["SMILES"])
        for row in manifest.get("pool_exploration", {}).get("routes", []):
            if row["status"] != "valid":
                continue
            path = output_dir / row["final_sdf"]
            mol = next(iter(Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)))
            if mol is None:
                raise ValueError(f"Cannot read valid final molecule: {path}")
            writer.writerow([row["smiles"]])
            sdf.write(mol)


def _summary_row(condition, manifest, args, full=None, *, failed=False):
    kind = condition.removeprefix("without_") if condition != "full" else None
    pool = manifest.get("pool_validation", {})
    counts = manifest.get("final_counts", {})
    sampled = full.get("pool_sampling", {}).get("member_counts", {}) if full else {}
    available = full.get("pool_validation", {}).get("accepted_source_counts", {}) if full else {}
    source_status = "not_excluded"
    if kind is not None:
        source_status = ("absent_from_full_pool" if not available.get(kind, 0) else
                         "not_sampled_in_full" if not sampled.get(kind, 0) else "sampled_in_full")
    return {
        "condition": condition, "run_status": "failed" if failed else manifest["run_status"],
        "seed": args.seed, "pool_size": manifest.get("pool_size"),
        "removed_states": pool.get("source_exclusion", {}).get("removed_states") if kind else 0,
        "excluded_type_members_in_full": sampled.get(kind, 0) if kind else None,
        "source_status": source_status,
        "requested": counts.get("requested", args.num_generate),
        "attempted": counts.get("attempted"), "valid_final": counts.get("valid_final"),
        "not_attempted": counts.get("not_attempted"), "validity_rate": counts.get("validity_rate"),
        "output_dir": str(args.output_dir),
    }


def _write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    if args.state_ablation is None:
        return _generate(args)
    root = args.output_dir.resolve()
    if root.exists() and not root.is_dir():
        raise FileExistsError(f"Output path is not a directory: {root}")
    kinds = ("full", *generation.STATE_POOL_TYPES) if args.state_ablation == "all" else (args.state_ablation,)
    runs = []
    for kind in kinds:
        run = copy.copy(args)
        run.state_ablation = kind
        run.exclude_state_types = [] if kind == "full" else [kind]
        condition = "full" if kind == "full" else f"without_{kind}"
        run.output_dir = root / condition if args.state_ablation == "all" else root
        if run.output_dir.exists() and (not run.output_dir.is_dir() or any(run.output_dir.iterdir())):
            raise FileExistsError(f"Select a fresh output directory: {run.output_dir}")
        runs.append((condition, run))
    summary = root / "state_ablation_summary.csv"
    if args.state_ablation == "all" and (summary.exists() or summary.with_suffix(".csv.tmp").exists()):
        raise FileExistsError(f"Summary already exists: {summary}")
    rows, full = [], None
    for condition, run in runs:
        manifest = None
        try:
            manifest = _generate(run)
            _export_final_molecules(manifest, run.output_dir)
        except (Exception, KeyboardInterrupt):
            if args.state_ablation == "all":
                try:
                    manifest = json.loads((run.output_dir / "generate_manifest.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    manifest = manifest or {}
                rows.append(_summary_row(condition, manifest, run, full, failed=True))
                _write_summary(summary, rows)
            raise
        if args.state_ablation != "all":
            return manifest
        if condition == "full":
            full = manifest
        rows.append(_summary_row(condition, manifest, run, full))
        _write_summary(summary, rows)
    print(f"State ablation summary: {summary}")
    return {"scope": "fixed_checkpoint_inference_state_sources", "summary_csv": str(summary), "conditions": rows}


if __name__ == "__main__":
    main()
