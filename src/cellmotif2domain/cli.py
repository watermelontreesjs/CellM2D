from __future__ import annotations

import argparse
from pathlib import Path

from .core import Cellmotif2domain, DomainCall, MotifWalk
from .io import export_cell_by_motif_csv, export_domains_csv


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def add_input_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cell-table", required=True, help="Input cell table: CSV, CSV.GZ, TSV, TSV.GZ or Parquet.")
    parser.add_argument("--x-col", default="x")
    parser.add_argument("--y-col", default="y")
    parser.add_argument("--celltype-col", default="cell_type")
    parser.add_argument("--sample-col", default="sample_id")
    parser.add_argument("--cell-id-col", default="cell_id")
    parser.add_argument("--output-dir", default="cellmotif2domain_output")


def add_motif_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--walk-length", type=int, default=10)
    parser.add_argument("--walks-per-cell", type=int, default=100)
    parser.add_argument("--motif-min-len", type=int, default=3)
    parser.add_argument("--motif-max-len", type=int, default=None)
    parser.add_argument("--max-selected-motifs", type=int, default=2000)
    parser.add_argument("--enrichment", type=parse_bool, default=True, help="true: analytic null log2 enrichment; false: log2 count matrix.")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--save-walks", action="store_true")


def add_domain_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--n-domains", type=int, required=True)
    parser.add_argument("--pca-components", type=int, default=30)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cellmotif2domain",
        description="Cellmotif2domain: spatial domain detection from cell coordinates and cell-type labels.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run motif construction and domain calling.")
    add_input_args(run_parser)
    add_motif_args(run_parser)
    add_domain_args(run_parser)
    run_parser.add_argument("--export-csv", action="store_true", help="Also export domain assignments and cell-by-motif matrix as CSV.GZ.")

    motif_parser = subparsers.add_parser("motifwalk", help="Build Delaunay graph and cell-by-motif feature matrix.")
    add_input_args(motif_parser)
    add_motif_args(motif_parser)
    motif_parser.add_argument("--export-csv", action="store_true", help="Also export the cell-by-motif matrix as CSV.GZ.")

    domain_parser = subparsers.add_parser("domaincall", help="Cluster a completed MotifWalk output directory.")
    domain_parser.add_argument("--motif-dir", required=True)
    domain_parser.add_argument("--output-dir", default=None)
    domain_parser.add_argument("--random-seed", type=int, default=42)
    add_domain_args(domain_parser)
    domain_parser.add_argument("--export-csv", action="store_true", help="Also export domain assignments as CSV.GZ.")

    export_parser = subparsers.add_parser("export-csv", help="Export existing outputs to CSV.GZ.")
    export_parser.add_argument("--motif-dir", required=True)
    export_parser.add_argument("--n-domains", type=int, default=None)
    export_parser.add_argument("--domains", action="store_true")
    export_parser.add_argument("--cell-by-motif", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "run":
        Cellmotif2domain(
            args.cell_table,
            n_domains=args.n_domains,
            x_col=args.x_col,
            y_col=args.y_col,
            celltype_col=args.celltype_col,
            sample_col=args.sample_col,
            cell_id_col=args.cell_id_col,
            output_dir=args.output_dir,
            walk_length=args.walk_length,
            walks_per_cell=args.walks_per_cell,
            motif_min_len=args.motif_min_len,
            motif_max_len=args.motif_max_len,
            max_selected_motifs=args.max_selected_motifs,
            enrichment=args.enrichment,
            n_jobs=args.n_jobs,
            random_seed=args.random_seed,
            save_walks=args.save_walks,
            pca_components=args.pca_components,
        )
        if args.export_csv:
            export_domains_csv(args.output_dir, args.n_domains)
            export_cell_by_motif_csv(args.output_dir)
    elif args.command == "motifwalk":
        MotifWalk(
            args.cell_table,
            x_col=args.x_col,
            y_col=args.y_col,
            celltype_col=args.celltype_col,
            sample_col=args.sample_col,
            cell_id_col=args.cell_id_col,
            output_dir=args.output_dir,
            walk_length=args.walk_length,
            walks_per_cell=args.walks_per_cell,
            motif_min_len=args.motif_min_len,
            motif_max_len=args.motif_max_len,
            max_selected_motifs=args.max_selected_motifs,
            enrichment=args.enrichment,
            n_jobs=args.n_jobs,
            random_seed=args.random_seed,
            save_walks=args.save_walks,
        )
        if args.export_csv:
            export_cell_by_motif_csv(args.output_dir)
    elif args.command == "domaincall":
        DomainCall(
            Path(args.motif_dir),
            n_domains=args.n_domains,
            output_dir=args.output_dir,
            random_seed=args.random_seed,
            pca_components=args.pca_components,
        )
        if args.export_csv:
            export_domains_csv(args.output_dir or args.motif_dir, args.n_domains)
    elif args.command == "export-csv":
        if not args.domains and not args.cell_by_motif:
            args.domains = True
            args.cell_by_motif = True
        if args.domains:
            if args.n_domains is None:
                raise SystemExit("--n-domains is required when exporting domains.")
            export_domains_csv(args.motif_dir, args.n_domains)
        if args.cell_by_motif:
            export_cell_by_motif_csv(args.motif_dir)


if __name__ == "__main__":
    main()
