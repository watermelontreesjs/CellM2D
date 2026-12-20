# CellM2D

CellM2D identifies spatial domains from cell coordinates and cell-type labels.
It constructs a separate Delaunay graph for each sample, extracts recurring
cell-type sequences from self-avoiding walks and measures their enrichment
relative to sample-specific cell-type frequencies. The main outputs are a
spatial domain label for each cell and a cell-by-motif feature matrix.

## Installation

Use Python 3.9 or later. To install the 0.1.0 release once available on PyPI:

```bash
python -m pip install CellM2D==0.1.0
```

To install directly from GitHub:

```bash
python -m pip install git+https://github.com/watermelontreesjs/CellM2D.git
```

Alternatively, from the root of a local checkout, run `python -m pip install .`.
Python imports are case-sensitive: use `from CellM2D import CellM2D`.

## Input data

Provide one row per cell. CellM2D reads CSV, compressed CSV, TSV, compressed TSV
and Parquet files. Parquet requires a pandas-compatible engine such as `pyarrow`.

| Column | Description |
| --- | --- |
| `sample_id` | Tissue section, field of view or core. Use separate IDs for separate coordinate systems. |
| `cell_id` | Cell identifier, unique within a sample. Generated if omitted. |
| `x`, `y` | Numeric cell coordinates in the same units. |
| `cell_type` | Cell-type annotation used to construct motifs. |

Example rows from [example_cells.csv](https://github.com/watermelontreesjs/CellM2D/blob/main/examples/example_cells.csv):

```csv
sample_id,cell_id,x,y,cell_type
sample_1,cell_001,0.0,0.0,Tumor
sample_1,cell_002,1.0,0.1,Tumor
sample_1,cell_003,2.0,-0.1,Tumor
sample_1,cell_004,0.2,1.1,Stroma
```

Use `sample_col`, `cell_id_col`, `x_col`, `y_col` and `celltype_col` to specify
different column names. Optional `dataset_id`, `true_domain` and `true_domain_id`
columns are carried through to the domain table but do not determine the clusters.

## Quick start

Run the following from the repository root using the complete example file,
or replace the input path with your own cell table and set `n_domains`.

```python
from CellM2D import CellM2D, export_cell_by_motif_csv, export_domains_csv

output_dir = "CellM2D_output"
domains = CellM2D(
    "examples/example_cells.csv",
    n_domains=3,
    output_dir=output_dir,
    walk_length=10,
    walks_per_cell=100,
    motif_min_len=3,
    motif_max_len=5,
    enrichment=True,
    random_seed=42,
)

print(domains[["sample_id", "cell_id", "CellM2D_raw", "CellM2D_smoothed"]].head())
print(export_domains_csv(output_dir, n_domains=3))
print(export_cell_by_motif_csv(output_dir))
```

The function returns a pandas DataFrame. The two export functions write
compressed CSV files and return their paths.

## Two-step usage

To compare several domain counts, run `MotifWalk` once. Each call to
`DomainCall` reuses the same motif matrix and saves a separate domain table.

```python
from CellM2D import MotifWalk, DomainCall, export_cell_by_motif_csv, export_domains_csv

motif_dir = MotifWalk(
    "examples/example_cells.csv",
    output_dir="CellM2D_output",
    walk_length=10,
    walks_per_cell=100,
    motif_min_len=3,
    motif_max_len=5,
    enrichment=True,
    random_seed=42,
)
export_cell_by_motif_csv(motif_dir)

for k in [2, 3, 4]:
    domains = DomainCall(motif_dir, n_domains=k, pca_components=30, random_seed=42)
    export_domains_csv(motif_dir, n_domains=k)
```

## Main parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `n_domains` | Required for domain calling | Number of spatial domains. |
| `walk_length` | `10` | Maximum number of cells in each walk, including the starting cell. |
| `walks_per_cell` | `100` | Number of walks initiated at each cell. |
| `motif_min_len` | `3` | Shortest motif in cells. |
| `motif_max_len` | `None` | By default, half the walk length rounded down, subject to the minimum length and a cap of 10. |
| `max_selected_motifs` | `2000` | Maximum number of motif features retained. |
| `enrichment` | `True` | Use log2 enrichment; set to `False` for log-transformed counts. |
| `pca_components` | `30` | Number of principal components before clustering. |
| `n_jobs` | `None` | Worker count for motif counting, selected automatically if omitted. |
| `random_seed` | `42` | Seed for walk sampling and clustering. |
| `save_walks` | `False` | Save sampled paths to disk. This can require substantial space. |

## Output files

Paths are relative to the chosen output directory. Replace `{k}` with the
number of domains, for example `3` in the quick start.

| File | Description |
| --- | --- |
| `outputs/domains/CellM2D_domains_k{k}.csv.gz` | Per-cell labels written by `export_domains_csv`. |
| `outputs/features/cell_by_motif_matrix.csv.gz` | Cell metadata and motif scores written by `export_cell_by_motif_csv`. |
| `outputs/domains/CellM2D_domains_k{k}.tsv.gz` | Native domain assignments. |
| `outputs/figures/CellM2D_smoothed_domain_k{k}.pdf` | Spatial map of smoothed labels. |
| `outputs/motifs/selected_motif_features.tsv` | Motif sequences and feature metadata. |
| `outputs/features/cell_selected_motif_log2_enrichment.npz` | Sparse matrix in enrichment mode. |
| `outputs/features/cell_selected_motif_counts.npz` | Sparse motif counts. |
| `run_manifest.json` | Sampling parameters and selected feature matrix. |

`CellM2D_raw` contains cluster assignments before smoothing. `CellM2D_smoothed`
contains labels after one round of majority voting on the spatial graph.
Use `sample_id` and `cell_id` together to match the domain and motif tables.
Motif columns are named like `motif_0001|B_cell T_cell Macrophage`. Positive
log2 enrichment scores indicate more occurrences than expected under the
sample-specific null model. For large datasets, use the sparse matrix instead
of exporting a dense CSV.
