from pathlib import Path

import pandas as pd

from CellM2D import CellM2D, export_cell_by_motif_csv, export_domains_csv
from CellM2D.cli import build_parser


def test_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cells = Path(__file__).resolve().parents[1] / "examples" / "example_cells.csv"
    args = build_parser().parse_args(["run", "--cell-table", str(cells), "--n-domains", "3"])
    assert args.output_dir == "CellM2D_output"
    result = CellM2D(cells, n_domains=3, n_jobs=1)
    assert result.cell_id.tolist() == pd.read_csv(cells).cell_id.tolist()
    assert {"CellM2D_raw", "CellM2D_smoothed"} <= set(result)
    domains = export_domains_csv(args.output_dir, 3)
    assert domains.name == "CellM2D_domains_k3.csv.gz"
    pd.testing.assert_frame_equal(pd.read_csv(domains), result, check_dtype=False)
    matrix = pd.read_csv(export_cell_by_motif_csv(args.output_dir))
    assert matrix.cell_id.equals(result.cell_id)
    assert not matrix.filter(regex="^motif_").empty
    assert (Path(args.output_dir) / "outputs/figures/CellM2D_smoothed_domain_k3.pdf").is_file()


def test_export_pre_rename_run(tmp_path):
    folder = tmp_path / "outputs" / "domains"
    folder.mkdir(parents=True)
    old = pd.DataFrame({"legacy_raw": [2], "legacy_smoothed": [1]})
    old.to_csv(folder / "legacy_domains_k3.tsv.gz", sep="\t", index=False)
    new = export_domains_csv(tmp_path, 3)
    assert new.name == "CellM2D_domains_k3.csv.gz"
    assert pd.read_csv(new).to_dict("list") == {"CellM2D_raw": [2], "CellM2D_smoothed": [1]}
