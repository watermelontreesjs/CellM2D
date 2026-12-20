from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import sparse


def _read_cells(motif_dir: str | Path) -> pd.DataFrame:
    motif_dir = Path(motif_dir)
    return pd.read_csv(motif_dir / "metadata" / "spatial_cells.tsv.gz", sep="\t", low_memory=False)


def _feature_matrix_name(motif_dir: str | Path) -> str:
    motif_dir = Path(motif_dir)
    manifest_file = motif_dir / "run_manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        return manifest.get("feature_matrix", "cell_selected_motif_log2_enrichment.npz")
    return "cell_selected_motif_log2_enrichment.npz"


def export_domains_csv(
    motif_dir: str | Path,
    n_domains: int,
    output_file: str | Path | None = None,
) -> Path:
    """Export domain assignments, normalizing older output prefixes to CellM2D."""
    domain_dir = Path(motif_dir) / "outputs" / "domains"
    suffix = f"_domains_k{int(n_domains)}.tsv.gz"
    input_file = domain_dir / f"CellM2D{suffix}"
    if not input_file.exists():
        # A pre-rename run may have a different prefix. Never guess between runs.
        candidates = list(domain_dir.glob(f"*{suffix}"))
        if not candidates:
            raise FileNotFoundError(f"Domain output not found for k={n_domains}: {input_file}")
        if len(candidates) > 1:
            raise ValueError(f"Multiple domain outputs for k={n_domains} in {domain_dir}")
        input_file = candidates[0]
    prefix = input_file.name.removesuffix(suffix)
    labels = {f"{prefix}_{key}": f"CellM2D_{key}" for key in ("raw", "smoothed")}
    domains = pd.read_csv(input_file, sep="\t", low_memory=False)
    domains = domains.rename(columns=labels, errors="raise")
    output_path = Path(output_file) if output_file is not None else domain_dir / f"CellM2D_domains_k{int(n_domains)}.csv.gz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    domains.to_csv(output_path, index=False, compression="gzip")
    return output_path


def export_cell_by_motif_csv(
    motif_dir: str | Path,
    output_file: str | Path | None = None,
    *,
    include_cell_metadata: bool = True,
) -> Path:
    """Export the selected cell-by-motif feature matrix to a dense CSV.GZ file.

    This is convenient for downstream analysis in R, Python or spreadsheet-style
    tools. For very large datasets, the native sparse NPZ output is more compact.
    """
    motif_dir = Path(motif_dir)
    feature_name = _feature_matrix_name(motif_dir)
    feature_file = motif_dir / "outputs" / "features" / feature_name
    motif_file = motif_dir / "outputs" / "motifs" / "selected_motif_features.tsv"
    if not feature_file.exists():
        raise FileNotFoundError(f"Feature matrix not found: {feature_file}")
    if not motif_file.exists():
        raise FileNotFoundError(f"Selected motif table not found: {motif_file}")

    matrix = sparse.load_npz(feature_file).tocsr()
    motifs = pd.read_csv(motif_file, sep="\t", low_memory=False)
    labels = motifs.get("motif_sequence", motifs["motif_key"].astype(str)).astype(str).tolist()
    labels = [f"motif_{idx + 1:04d}|{label}" for idx, label in enumerate(labels)]
    features = pd.DataFrame.sparse.from_spmatrix(matrix, columns=labels)

    if include_cell_metadata:
        cells = _read_cells(motif_dir)
        keep = [col for col in ["dataset_id", "sample_id", "cell_id", "x", "y", "cell_type"] if col in cells.columns]
        features = pd.concat([cells[keep].reset_index(drop=True), features.reset_index(drop=True)], axis=1)

    output_path = Path(output_file) if output_file is not None else motif_dir / "outputs" / "features" / "cell_by_motif_matrix.csv.gz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, compression="gzip")
    return output_path
