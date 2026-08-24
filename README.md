# Cellmotif2domain

Cellmotif2domain identifies spatial domains from single-cell spatial motifs using recurrent cell-type motifs. It only requires spatial coordinates and cell-type labels as input. The method builds a sample-wise Delaunay graph, extracts graph-constrained cell-type motifs, calculates cell-level motif enrichment against a sample-specific null model, and clusters the resulting cell-by-motif matrix into spatial domains.

The package is suited for single-cell spatial proteomics, spatial transcriptomics after cell typing, and other imaging-based spatial omics datasets.

## Installation

Install from PyPI:

```bash
pip install cellmotif2domain
```

Alternatively, install the latest version from GitHub:

```bash
pip install git+https://github.com/watermelontreesjs/Cellmotif2domain.git
```

Core dependencies are installed automatically, including `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `numba`, and `threadpoolctl`.

## Input Data

Cellmotif2domain expects one cell-level table in CSV, CSV.GZ, TSV, TSV.GZ or Parquet format. Each row is one cell.

Required columns:

| Column | Meaning |
| --- | --- |
| `sample_id` | Tissue section, FOV, core, or sample identifier. Graphs are built separately for each sample. |
| `cell_id` | Unique cell identifier. |
| `x` | Spatial x coordinate. |
| `y` | Spatial y coordinate. |
| `cell_type` | Cell-type label used for motif construction. |

Optional columns:

| Column | Meaning |
| --- | --- |
| `dataset_id` | Dataset or cohort name. |
| `true_domain` | Reference spatial-domain annotation, if available. |
| `true_domain_id` | Numeric reference-domain annotation, if available. |

Example:

```csv
sample_id,cell_id,x,y,cell_type
sample_1,cell_001,0.0,0.0,Tumor
sample_1,cell_002,1.0,0.1,Tumor
sample_1,cell_003,0.2,1.1,Stroma
sample_1,cell_004,1.2,1.0,T_cell
sample_2,cell_001,0.1,0.2,B_cell
```

If your columns have different names, pass them with `--x-col`, `--y-col`, `--sample-col`, `--cell-id-col`, and `--celltype-col`.

## Quick Start

Run motif construction and domain calling in one Python script:

```python
from cellmotif2domain import Cellmotif2domain
from cellmotif2domain import export_cell_by_motif_csv, export_domains_csv

output_dir = "results/cellmotif2domain_k8"

domains = Cellmotif2domain(
    "cells.csv",
    n_domains=8,
    x_col="x",
    y_col="y",
    celltype_col="cell_type",
    sample_col="sample_id",
    cell_id_col="cell_id",
    output_dir=output_dir,
    walk_length=10,
    walks_per_cell=100,
    motif_min_len=3,
    motif_max_len=5,
    max_selected_motifs=2000,
    enrichment=True,
    n_jobs=16,
    random_seed=42,
)

# Optional CSV exports for downstream analysis.
export_domains_csv(output_dir, n_domains=8)
export_cell_by_motif_csv(output_dir)
```

The returned `domains` object is a pandas DataFrame containing one row per cell and the predicted domain labels.

## Two-Step Usage

For exploring multiple `k` values, build the motif matrix once and call domains repeatedly:

```python
from cellmotif2domain import MotifWalk, DomainCall
from cellmotif2domain import export_cell_by_motif_csv, export_domains_csv

motif_dir = MotifWalk(
    "cells.csv",
    x_col="x",
    y_col="y",
    celltype_col="cell_type",
    sample_col="sample_id",
    cell_id_col="cell_id",
    output_dir="results/motifwalk_L10",
    walk_length=10,
    walks_per_cell=100,
    motif_min_len=3,
    motif_max_len=5,
    max_selected_motifs=2000,
    enrichment=True,
    n_jobs=16,
    random_seed=42,
)

export_cell_by_motif_csv(motif_dir)

for k in [8, 12, 16]:
    DomainCall(motif_dir, n_domains=k, pca_components=30, random_seed=42)
    export_domains_csv(motif_dir, n_domains=k)
```

This two-step workflow is recommended when comparing several candidate domain numbers.

## Optional Command-Line Usage

After installation, the package also provides a command-line interface. If the `cellmotif2domain` command is not found because your environment `PATH` is not updated, use `python -m cellmotif2domain.cli` instead.

```bash
python -m cellmotif2domain.cli run \
  --cell-table cells.csv \
  --sample-col sample_id \
  --cell-id-col cell_id \
  --x-col x \
  --y-col y \
  --celltype-col cell_type \
  --n-domains 8 \
  --output-dir results/cellmotif2domain_k8 \
  --walk-length 10 \
  --walks-per-cell 100 \
  --motif-min-len 3 \
  --motif-max-len 5 \
  --max-selected-motifs 2000 \
  --n-jobs 16 \
  --export-csv
```

The older internal name `SpaMotifDomain` is kept as an alias for compatibility, but new analyses should use `Cellmotif2domain`.

## Main Parameters

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `--n-domains` | required | Number of spatial domains to call. |
| `--walk-length` | `10` | Length of graph-constrained random walks. |
| `--walks-per-cell` | `100` | Number of seeded walks requested per cell. |
| `--motif-min-len` | `3` | Minimum cell-type motif length. |
| `--motif-max-len` | `walk_length / 2`, capped at `10` | Maximum motif length. |
| `--max-selected-motifs` | `2000` | Number of selected motif features used for clustering. |
| `--enrichment` | `true` | Use analytic null-model log2 enrichment instead of raw log2 counts. |
| `--pca-components` | `30` | PCA dimensions before clustering. |
| `--n-jobs` | auto | CPU threads for motif counting. |
| `--save-walks` | off | Save raw walk paths. This can be large. |

Recommended starting point: `walk_length=10`, `walks_per_cell=100`, `motif_min_len=3`, `motif_max_len=5`, `enrichment=true`, and `max_selected_motifs=2000`.

## Output Files

For an output directory such as `results/cellmotif2domain_k8`, the main files are:

| File | Description |
| --- | --- |
| `metadata/spatial_cells.tsv.gz` | Cleaned input cell table with encoded cell types. |
| `outputs/graphs/spatial_delaunay_neighbors.npy` | Delaunay graph neighbor array. |
| `outputs/graphs/spatial_delaunay_graph_summary.tsv` | Per-sample graph summary. |
| `outputs/motifs/motif_counts_L*_L*.tsv.gz` | Global candidate motif counts. |
| `outputs/motifs/selected_motif_features.tsv` | Selected motifs with motif sequence and count/prevalence metadata. |
| `outputs/motifs/selected_motif_analytic_background.tsv` | Observed/expected motif counts under the analytic null model. |
| `outputs/features/cell_selected_motif_counts.npz` | Sparse cell-by-motif count matrix. |
| `outputs/features/cell_selected_motif_log2_enrichment.npz` | Sparse cell-by-motif log2 enrichment matrix. |
| `outputs/features/cell_by_motif_matrix.csv.gz` | CSV export of the selected cell-by-motif matrix when `--export-csv` is used. |
| `outputs/domains/cellmotif2domain_domains_k*.tsv.gz` | Domain assignments per cell. |
| `outputs/domains/cellmotif2domain_domains_k*.csv.gz` | CSV export of domain assignments when `--export-csv` is used. |
| `outputs/figures/cellmotif2domain_smoothed_domain_k*.pdf` | Spatial domain map as editable PDF. |

The domain table contains:

| Column | Meaning |
| --- | --- |
| `cell_id`, `sample_id`, `x`, `y`, `cell_type` | Cell metadata. |
| `cellmotif2domain_raw` | Cluster label before spatial smoothing. |
| `cellmotif2domain_smoothed` | Cluster label after one round of Delaunay-neighbor majority smoothing. |

The cell-by-motif CSV uses columns named like:

```text
motif_0001|B_cell-T_cell-Macrophage
```

Values are log2 enrichment scores when `--enrichment true` is used. A value above `0` means the motif is enriched relative to the sample-specific null expectation.
