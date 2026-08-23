#!/usr/bin/env python
from __future__ import annotations

import gzip
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from threadpoolctl import threadpool_limits
except Exception:  # pragma: no cover
    threadpool_limits = None

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/cellmotif2domain_numba")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/cellmotif2domain_mpl")

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import Delaunay, QhullError, cKDTree
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None


RANDOM_WALK_MAX_WALKS_PER_CELL = 1600
MAX_MOTIF_LEN = 10
TARGET_WINDOWS_PER_WALK = 25


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def safe_name(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))
    return text.strip("_") or "sample"


def ensure_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "metadata": output_dir / "metadata",
        "graphs": output_dir / "outputs" / "graphs",
        "walks": output_dir / "outputs" / "walks",
        "motifs": output_dir / "outputs" / "motifs",
        "features": output_dir / "outputs" / "features",
        "domains": output_dir / "outputs" / "domains",
        "figures": output_dir / "outputs" / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def read_cell_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffix.endswith(".csv") or suffix.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    if suffix.endswith(".tsv") or suffix.endswith(".tsv.gz") or suffix.endswith(".txt"):
        return pd.read_csv(path, sep="\t", low_memory=False)
    raise ValueError(f"Unsupported input table format: {path}")


def write_tsv_gz(df: pd.DataFrame, path: Path) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        df.to_csv(handle, sep="\t", index=False)


def prepare_cells(
    cell_table: str | Path,
    *,
    x_col: str,
    y_col: str,
    celltype_col: str,
    sample_col: str,
    cell_id_col: str | None,
    output_dir: Path,
) -> tuple[pd.DataFrame, dict[int, str]]:
    cells = read_cell_table(cell_table)
    required = [x_col, y_col, celltype_col, sample_col]
    missing = [x for x in required if x not in cells.columns]
    if missing:
        raise ValueError(f"Input table is missing required columns: {missing}")

    out = pd.DataFrame(
        {
            "x": pd.to_numeric(cells[x_col], errors="coerce"),
            "y": pd.to_numeric(cells[y_col], errors="coerce"),
            "cell_type": cells[celltype_col].astype(str),
            "sample_id": cells[sample_col].astype(str),
        }
    )
    if cell_id_col and cell_id_col in cells.columns:
        out["cell_id"] = cells[cell_id_col].astype(str)
    elif "cell_id" in cells.columns:
        out["cell_id"] = cells["cell_id"].astype(str)
    else:
        out["cell_id"] = [f"cell_{i:09d}" for i in range(len(out))]

    if "true_domain" in cells.columns:
        out["true_domain"] = cells["true_domain"].astype(str)
    elif "domain" in cells.columns:
        out["true_domain"] = cells["domain"].astype(str)
    if "true_domain_id" in cells.columns:
        out["true_domain_id"] = cells["true_domain_id"]
    elif "domain_id" in cells.columns:
        out["true_domain_id"] = cells["domain_id"]
    if "dataset_id" in cells.columns:
        out["dataset_id"] = cells["dataset_id"].astype(str)

    out = out.dropna(subset=["x", "y", "cell_type", "sample_id"]).reset_index(drop=True)
    types = sorted(out["cell_type"].unique().tolist())
    type_to_id = {name: idx for idx, name in enumerate(types)}
    id_to_type = {idx: name for name, idx in type_to_id.items()}
    out["cell_type_id"] = out["cell_type"].map(type_to_id).astype(np.int16)
    write_tsv_gz(out, output_dir / "metadata" / "spatial_cells.tsv.gz")
    pd.DataFrame({"cell_type_id": list(id_to_type), "cell_type": list(id_to_type.values())}).to_csv(
        output_dir / "metadata" / "cell_type_encoding.tsv", sep="\t", index=False
    )
    return out, id_to_type


def knn_fallback_edges(coords: np.ndarray, fallback_k: int) -> tuple[np.ndarray, np.ndarray]:
    n = coords.shape[0]
    if n < 2:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    k = min(fallback_k + 1, n)
    tree = cKDTree(coords)
    distances, indices = tree.query(coords, k=k)
    indices = np.asarray(indices)
    distances = np.asarray(distances)
    if indices.ndim == 1:
        indices = indices[:, None]
        distances = distances[:, None]
    src = np.repeat(np.arange(n, dtype=np.int64), indices.shape[1] - 1)
    dst = indices[:, 1:].reshape(-1).astype(np.int64)
    pairs = np.sort(np.column_stack([src, dst]), axis=1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    lengths = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1).astype(np.float32)
    return pairs, lengths


def build_delaunay_graph(
    cells: pd.DataFrame,
    *,
    edge_length_quantile: float = 0.95,
    fallback_k: int = 6,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    n_cells = len(cells)
    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    summary_rows: list[dict[str, Any]] = []

    for sample, idx_values in cells.groupby("sample_id", sort=False).indices.items():
        idx = np.asarray(idx_values, dtype=np.int64)
        coords = cells.loc[idx, ["x", "y"]].to_numpy(dtype=np.float64)
        n = len(idx)
        log(f"Building Delaunay graph for sample={sample}, cells={n:,}")
        method = "delaunay"
        if n < 2:
            pairs = np.empty((0, 2), dtype=np.int64)
            lengths = np.empty(0, dtype=np.float32)
            method = "none"
        elif n == 2:
            pairs = np.asarray([[0, 1]], dtype=np.int64)
            lengths = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1).astype(np.float32)
            method = "two_node_edge"
        else:
            try:
                tri = Delaunay(coords, qhull_options="QJ")
                simplices = tri.simplices.astype(np.int64)
                pairs = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
                pairs = np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1)
                pairs = np.unique(pairs, axis=0)
                lengths = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1).astype(np.float32)
            except (QhullError, ValueError):
                method = "knn_fallback"
                pairs, lengths = knn_fallback_edges(coords, fallback_k)

        n_before = len(pairs)
        cutoff = np.nan
        if len(pairs) > 0 and 0.0 < edge_length_quantile < 1.0:
            cutoff = float(np.quantile(lengths, edge_length_quantile))
            keep = lengths <= cutoff
            if np.any(keep):
                pairs = pairs[keep]
                lengths = lengths[keep]
                method = f"{method}_q{edge_length_quantile:g}"

        degree = np.zeros(n, dtype=np.int32)
        if len(pairs) > 0:
            src = idx[pairs[:, 0]]
            dst = idx[pairs[:, 1]]
            src_parts.append(np.concatenate([src, dst]).astype(np.int64))
            dst_parts.append(np.concatenate([dst, src]).astype(np.int64))
            dist_parts.append(np.concatenate([lengths, lengths]).astype(np.float32))
            degree = np.bincount(np.concatenate([pairs[:, 0], pairs[:, 1]]), minlength=n).astype(np.int32)

        summary_rows.append(
            {
                "sample_id": sample,
                "n_cells": n,
                "graph_method": method,
                "n_edges_before_filter": int(n_before),
                "n_edges_after_filter": int(len(pairs)),
                "edge_length_cutoff": cutoff,
                "zero_degree_cells": int(np.sum(degree == 0)),
                "max_degree": int(degree.max(initial=0)),
            }
        )

    if not src_parts:
        return np.full((n_cells, 1), -1, dtype=np.int32), np.full((n_cells, 1), np.nan, dtype=np.float32), pd.DataFrame(summary_rows)

    src_all = np.concatenate(src_parts)
    dst_all = np.concatenate(dst_parts)
    dist_all = np.concatenate(dist_parts)
    degree_all = np.bincount(src_all, minlength=n_cells).astype(np.int32)
    max_degree = max(1, int(degree_all.max(initial=0)))
    neighbors = np.full((n_cells, max_degree), -1, dtype=np.int32)
    distances = np.full((n_cells, max_degree), np.nan, dtype=np.float32)
    order = np.lexsort((dst_all, src_all))
    src_sorted = src_all[order]
    dst_sorted = dst_all[order]
    dist_sorted = dist_all[order]
    starts = np.r_[0, np.flatnonzero(np.diff(src_sorted)) + 1]
    ends = np.r_[starts[1:], len(src_sorted)]
    for start, end in zip(starts, ends):
        row = int(src_sorted[start])
        count = end - start
        neighbors[row, :count] = dst_sorted[start:end].astype(np.int32)
        distances[row, :count] = dist_sorted[start:end].astype(np.float32)
    log(f"Delaunay graph summary: directed_edges={len(src_all):,}, max_degree={max_degree}, zero_degree_cells={int(np.sum(degree_all == 0)):,}")
    return neighbors, distances, pd.DataFrame(summary_rows)


def sort_neighbor_arrays(neighbors: np.ndarray, distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sorted_neighbors = np.full_like(neighbors, -1)
    sorted_distances = np.full_like(distances, np.inf)
    for i in range(neighbors.shape[0]):
        valid = neighbors[i] >= 0
        if not np.any(valid):
            continue
        nb = neighbors[i, valid]
        dist = distances[i, valid]
        order = np.lexsort((nb, dist))
        n_valid = len(order)
        sorted_neighbors[i, :n_valid] = nb[order]
        sorted_distances[i, :n_valid] = dist[order]
    return sorted_neighbors, sorted_distances


def resolve_effective_walks_per_cell(requested_walks: int) -> int:
    return max(1, min(int(requested_walks), RANDOM_WALK_MAX_WALKS_PER_CELL))


def resolve_motif_window_stride(walk_length: int) -> int:
    return max(1, int(math.ceil(max(1, int(walk_length)) / TARGET_WINDOWS_PER_WALK)))


if njit is not None:
    @njit(cache=False)
    def _next_random_state(state):
        return state * np.uint64(2862933555777941757) + np.uint64(3037000493)

    @njit(cache=False)
    def generate_random_walks(neighbors, distances, x, y, walk_length, walks_per_cell, random_seed):
        n_cells, k = neighbors.shape
        out = np.full((n_cells * walks_per_cell, walk_length), -1, dtype=np.int32)
        for start in range(n_cells):
            degree = 0
            for j in range(k):
                if neighbors[start, j] >= 0:
                    degree += 1
            for walk_idx in range(walks_per_cell):
                row = start * walks_per_cell + walk_idx
                out[row, 0] = start
                if walk_length <= 1 or degree == 0:
                    continue
                state = np.uint64(random_seed + 1) ^ (np.uint64(row + 1) * np.uint64(11400714819323198485))
                previous = -1
                current = start
                for step in range(1, walk_length):
                    candidate_count = 0
                    for j in range(k):
                        nb = neighbors[current, j]
                        if nb < 0 or nb == previous:
                            continue
                        visited = False
                        for past_step in range(step):
                            if out[row, past_step] == nb:
                                visited = True
                                break
                        if not visited:
                            candidate_count += 1
                    if candidate_count == 0:
                        break
                    state = _next_random_state(state)
                    target_rank = int(state % np.uint64(candidate_count))
                    seen = 0
                    chosen = -1
                    for j in range(k):
                        nb = neighbors[current, j]
                        if nb < 0:
                            continue
                        if nb == previous:
                            continue
                        visited = False
                        for past_step in range(step):
                            if out[row, past_step] == nb:
                                visited = True
                                break
                        if visited:
                            continue
                        if seen == target_rank:
                            chosen = nb
                            break
                        seen += 1
                    if chosen < 0:
                        break
                    out[row, step] = chosen
                    previous = current
                    current = chosen
        return out

    @njit(cache=False)
    def smooth_labels_majority(labels, neighbors, n_clusters, iterations):
        out = labels.copy()
        counts = np.zeros(n_clusters, dtype=np.int32)
        for _ in range(iterations):
            current = out.copy()
            for i in range(out.shape[0]):
                for c in range(n_clusters):
                    counts[c] = 0
                if 0 <= current[i] < n_clusters:
                    counts[current[i]] += 1
                for j in range(neighbors.shape[1]):
                    nb = neighbors[i, j]
                    if nb >= 0:
                        lab = current[nb]
                        if 0 <= lab < n_clusters:
                            counts[lab] += 1
                best = current[i]
                best_count = -1
                for c in range(n_clusters):
                    if counts[c] > best_count:
                        best_count = counts[c]
                        best = c
                out[i] = best
        return out
else:  # pragma: no cover
    def generate_random_walks(neighbors, distances, x, y, walk_length, walks_per_cell, random_seed):
        n_cells, k = neighbors.shape
        out = np.full((n_cells * walks_per_cell, walk_length), -1, dtype=np.int32)
        rng = np.random.default_rng(int(random_seed))
        for start in range(n_cells):
            for walk_idx in range(walks_per_cell):
                row = start * walks_per_cell + walk_idx
                out[row, 0] = start
                previous = -1
                current = start
                for step in range(1, walk_length):
                    visited = set(int(x) for x in out[row, :step] if int(x) >= 0)
                    candidates = [
                        int(nb)
                        for nb in neighbors[current]
                        if nb >= 0 and int(nb) != previous and int(nb) not in visited
                    ]
                    if not candidates:
                        break
                    chosen = int(candidates[int(rng.integers(0, len(candidates)))])
                    out[row, step] = chosen
                    previous, current = current, chosen
        return out

    def smooth_labels_majority(labels, neighbors, n_clusters, iterations):
        out = labels.copy()
        for _ in range(iterations):
            current = out.copy()
            for i in range(len(out)):
                vals = [current[i]]
                vals.extend(current[nb] for nb in neighbors[i] if nb >= 0)
                out[i] = Counter(vals).most_common(1)[0][0]
        return out


def encode_type_sequence_matrix(paths_chunk: np.ndarray, type_codes: np.ndarray, pos: int, length: int, base: int) -> tuple[np.ndarray, np.ndarray]:
    segment = paths_chunk[:, pos : pos + length]
    valid = np.all(segment >= 0, axis=1)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return np.empty(0, dtype=np.int64), valid_idx
    seq = type_codes[segment[valid_idx]].astype(np.int64) + 1
    fwd = np.zeros(seq.shape[0], dtype=np.int64)
    rev = np.zeros(seq.shape[0], dtype=np.int64)
    for j in range(length):
        fwd = fwd * base + seq[:, j]
        rev = rev * base + seq[:, length - 1 - j]
    return np.minimum(fwd, rev), valid_idx


def decode_motif_key(key: int, base: int) -> tuple[int, ...]:
    values = []
    key = int(key)
    while key > 0:
        values.append(int(key % base) - 1)
        key //= base
    return tuple(reversed(values))


def motif_to_sequence(key: int, base: int, id_to_type: dict[int, str]) -> str:
    return " ".join(id_to_type[int(x)] for x in decode_motif_key(int(key), base))


def count_global_motifs(paths: np.ndarray, type_codes: np.ndarray, base: int, min_len: int, max_len: int, chunk_walks: int, n_jobs: int, position_stride: int = 1) -> Counter:
    def count_chunk(start: int, end: int) -> Counter:
        counts: Counter[int] = Counter()
        chunk = paths[start:end]
        span = chunk.shape[1]
        stride = max(1, int(position_stride))
        for length in range(min_len, max_len + 1):
            for pos in range(0, span - length + 1, stride):
                keys, _ = encode_type_sequence_matrix(chunk, type_codes, pos, length, base)
                if keys.size:
                    unique, values = np.unique(keys, return_counts=True)
                    counts.update(dict(zip(unique.tolist(), values.astype(np.int64).tolist())))
        return counts

    n_walks = paths.shape[0]
    starts = list(range(0, n_walks, chunk_walks))
    n_jobs = max(1, min(int(n_jobs), len(starts)))
    total = Counter()
    if n_jobs == 1:
        for i, start in enumerate(starts, 1):
            total.update(count_chunk(start, min(start + chunk_walks, n_walks)))
            if i % 5 == 0 or start + chunk_walks >= n_walks:
                log(f"Global motif count processed walks {min(start + chunk_walks, n_walks):,}/{n_walks:,}")
        return total

    log(f"Parallel global motif counting: chunks={len(starts):,}, chunk_walks={chunk_walks:,}, n_jobs={n_jobs}")
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        futures = {executor.submit(count_chunk, s, min(s + chunk_walks, n_walks)): s for s in starts}
        done_walks = 0
        done_chunks = 0
        for future in as_completed(futures):
            s = futures[future]
            end = min(s + chunk_walks, n_walks)
            total.update(future.result())
            done_walks += end - s
            done_chunks += 1
            if done_chunks % 5 == 0 or done_chunks == len(starts):
                log(f"Global motif count completed walks {done_walks:,}/{n_walks:,} ({done_chunks}/{len(starts)} chunks)")
    return total



def paths_to_type_paths(paths_chunk: np.ndarray, type_codes: np.ndarray) -> np.ndarray:
    type_paths = np.zeros(paths_chunk.shape, dtype=np.int16)
    valid = paths_chunk >= 0
    if np.any(valid):
        type_paths[valid] = type_codes[paths_chunk[valid]].astype(np.int16) + 1
    return type_paths


if njit is not None:
    @njit(cache=False, nogil=True)
    def _binary_search_int64(values, target):
        left = 0
        right = values.shape[0]
        while left < right:
            mid = (left + right) // 2
            current = values[mid]
            if current < target:
                left = mid + 1
            elif current > target:
                right = mid
            else:
                return mid
        return -1

    @njit(cache=False, nogil=True)
    def _count_selected_motifs_type_paths_numba(type_paths, selected_keys, base, min_len, max_len, position_stride):
        n_walks, span = type_paths.shape
        counts = np.zeros(selected_keys.shape[0], dtype=np.float64)
        opportunities = 0
        for i in range(n_walks):
            for length in range(min_len, max_len + 1):
                last_start = span - length + 1
                for pos in range(0, last_start, position_stride):
                    fwd = 0
                    rev = 0
                    valid = True
                    for j in range(length):
                        left_value = type_paths[i, pos + j]
                        if left_value <= 0:
                            valid = False
                            break
                        right_value = type_paths[i, pos + length - 1 - j]
                        fwd = fwd * base + left_value
                        rev = rev * base + right_value
                    if not valid:
                        continue
                    opportunities += 1
                    key = fwd if fwd < rev else rev
                    selected_idx = _binary_search_int64(selected_keys, key)
                    if selected_idx >= 0:
                        counts[selected_idx] += 1.0
        return counts, opportunities

    @njit(cache=False, nogil=True)
    def _selected_motif_events_chunk_numba(type_paths, rows_for_walks, selected_keys, base, min_len, max_len, n_cells, position_stride):
        n_walks, span = type_paths.shape
        row_opportunities = np.zeros(n_cells, dtype=np.float32)
        hit_count = 0
        for i in range(n_walks):
            row = rows_for_walks[i]
            for length in range(min_len, max_len + 1):
                last_start = span - length + 1
                for pos in range(0, last_start, position_stride):
                    fwd = 0
                    rev = 0
                    valid = True
                    for j in range(length):
                        left_value = type_paths[i, pos + j]
                        if left_value <= 0:
                            valid = False
                            break
                        right_value = type_paths[i, pos + length - 1 - j]
                        fwd = fwd * base + left_value
                        rev = rev * base + right_value
                    if not valid:
                        continue
                    row_opportunities[row] += 1.0
                    key = fwd if fwd < rev else rev
                    selected_idx = _binary_search_int64(selected_keys, key)
                    if selected_idx >= 0:
                        hit_count += 1

        event_rows = np.empty(hit_count, dtype=np.int32)
        event_cols = np.empty(hit_count, dtype=np.int32)
        cursor = 0
        for i in range(n_walks):
            row = rows_for_walks[i]
            for length in range(min_len, max_len + 1):
                last_start = span - length + 1
                for pos in range(0, last_start, position_stride):
                    fwd = 0
                    rev = 0
                    valid = True
                    for j in range(length):
                        left_value = type_paths[i, pos + j]
                        if left_value <= 0:
                            valid = False
                            break
                        right_value = type_paths[i, pos + length - 1 - j]
                        fwd = fwd * base + left_value
                        rev = rev * base + right_value
                    if not valid:
                        continue
                    key = fwd if fwd < rev else rev
                    selected_idx = _binary_search_int64(selected_keys, key)
                    if selected_idx >= 0:
                        event_rows[cursor] = row
                        event_cols[cursor] = selected_idx
                        cursor += 1
        return event_rows, event_cols, row_opportunities


def require_numba_for_counting() -> None:
    if njit is None:
        raise RuntimeError("Cellmotif2domain selected-motif counting requires numba for the optimized implementation.")


def count_selected_motifs_global(
    paths: np.ndarray,
    type_codes: np.ndarray,
    selected_keys: np.ndarray,
    base: int,
    min_len: int,
    max_len: int,
    chunk_walks: int,
    position_stride: int = 1,
) -> tuple[np.ndarray, int]:
    require_numba_for_counting()
    selected_keys = np.sort(selected_keys.astype(np.int64))
    counts = np.zeros(len(selected_keys), dtype=np.float64)
    opportunities = 0
    type_codes = np.asarray(type_codes, dtype=np.int16)
    n_walks = paths.shape[0]
    for start in range(0, n_walks, chunk_walks):
        end = min(start + chunk_walks, n_walks)
        type_chunk = paths_to_type_paths(paths[start:end], type_codes)
        chunk_counts, chunk_opportunities = _count_selected_motifs_type_paths_numba(
            type_chunk, selected_keys, int(base), int(min_len), int(max_len), int(position_stride)
        )
        counts += chunk_counts
        opportunities += int(chunk_opportunities)
    return counts, opportunities


def build_feature_matrix(
    paths: np.ndarray,
    type_codes: np.ndarray,
    selected_keys: np.ndarray,
    n_cells: int,
    walks_per_cell: int,
    base: int,
    min_len: int,
    max_len: int,
    chunk_walks: int,
    position_stride: int = 1,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    require_numba_for_counting()
    selected_keys = np.sort(selected_keys.astype(np.int64))
    n_features = len(selected_keys)
    matrix = sparse.csr_matrix((n_cells, n_features), dtype=np.float32)
    row_opportunities = np.zeros(n_cells, dtype=np.float32)
    type_codes = np.asarray(type_codes, dtype=np.int16)
    n_walks = paths.shape[0]
    for start in range(0, n_walks, chunk_walks):
        end = min(start + chunk_walks, n_walks)
        type_chunk = paths_to_type_paths(paths[start:end], type_codes)
        rows_for_walks = (np.arange(start, end, dtype=np.int64) // walks_per_cell).astype(np.int32)
        rr, cc, chunk_opportunities = _selected_motif_events_chunk_numba(
            type_chunk,
            rows_for_walks,
            selected_keys,
            int(base),
            int(min_len),
            int(max_len),
            int(n_cells),
            int(position_stride),
        )
        row_opportunities += chunk_opportunities
        if rr.size:
            data = np.ones(rr.shape[0], dtype=np.float32)
            chunk_matrix = sparse.coo_matrix((data, (rr, cc)), shape=(n_cells, n_features), dtype=np.float32).tocsr()
            matrix = matrix + chunk_matrix
        if (start // chunk_walks + 1) % 5 == 0 or end == n_walks:
            log(f"Feature matrix processed walks {end:,}/{n_walks:,}; nnz={matrix.nnz:,}")
    matrix.eliminate_zeros()
    return matrix.tocsr(), row_opportunities


def compute_log2_counts(counts_matrix: sparse.csr_matrix, features_dir: Path) -> sparse.csr_matrix:
    log_counts = counts_matrix.copy().astype(np.float32)
    log_counts.data = np.log2(log_counts.data + 1.0).astype(np.float32)
    sparse.save_npz(features_dir / "cell_selected_motif_log2_counts.npz", log_counts)
    return log_counts


def compute_row_length_opportunities(
    paths: np.ndarray,
    n_cells: int,
    walks_per_cell: int,
    min_len: int,
    max_len: int,
    position_stride: int = 1,
) -> np.ndarray:
    lengths = np.arange(int(min_len), int(max_len) + 1, dtype=np.int32)
    opportunities = np.zeros((int(n_cells), len(lengths)), dtype=np.float32)
    if len(lengths) == 0 or paths.shape[0] == 0:
        return opportunities

    path_len = int(paths.shape[1])
    stride = max(1, int(position_stride))
    rows_for_walks = (np.arange(paths.shape[0], dtype=np.int64) // int(walks_per_cell)).astype(np.int64)
    valid_rows = rows_for_walks < int(n_cells)
    if not np.all(valid_rows):
        rows_for_walks = rows_for_walks[valid_rows]
        paths = paths[valid_rows]

    if not np.any(paths < 0):
        counts_per_length = np.maximum(0, ((path_len - lengths) // stride) + 1).astype(np.float32) * float(walks_per_cell)
        opportunities[:, :] = counts_per_length[None, :]
        return opportunities

    for length_idx, length in enumerate(lengths):
        width = path_len - int(length) + 1
        if width <= 0:
            continue
        row_counts = np.zeros(int(n_cells), dtype=np.float32)
        for pos in range(0, width, stride):
            valid = np.all(paths[:, pos : pos + int(length)] >= 0, axis=1)
            if np.any(valid):
                row_counts += np.bincount(rows_for_walks[valid], minlength=int(n_cells)).astype(np.float32)
        opportunities[:, length_idx] = row_counts
    return opportunities


def compute_sample_null_frequencies(
    cells: pd.DataFrame,
    type_codes: np.ndarray,
    base: int,
    pseudocount: float,
) -> tuple[np.ndarray, np.ndarray]:
    n_cells = len(cells)
    type_codes = np.asarray(type_codes, dtype=np.int16)
    n_types = int(base) - 1
    sample_codes = np.zeros(n_cells, dtype=np.int32)
    sample_freqs: list[np.ndarray] = []
    for sample_idx, (_, idx) in enumerate(cells.groupby("sample_id", sort=False).indices.items()):
        idx = np.asarray(idx, dtype=np.int64)
        sample_codes[idx] = sample_idx
        counts = np.bincount(type_codes[idx], minlength=n_types).astype(np.float64)
        freqs = (counts + float(pseudocount)) / (counts.sum() + float(pseudocount) * max(n_types, 1))
        sample_freqs.append(freqs)
    sample_freq = np.vstack(sample_freqs) if sample_freqs else np.zeros((0, n_types), dtype=np.float64)
    return sample_codes, sample_freq


def compute_expected_probabilities_for_motifs(
    selected_keys: np.ndarray,
    sample_freq: np.ndarray,
    base: int,
) -> np.ndarray:
    selected_keys = np.asarray(selected_keys, dtype=np.int64)
    expected_prob = np.zeros((sample_freq.shape[0], selected_keys.size), dtype=np.float32)
    for feature_idx, key in enumerate(selected_keys):
        seq = np.asarray(decode_motif_key(int(key), int(base)), dtype=np.int64)
        if seq.size == 0:
            continue
        prob_forward = np.prod(sample_freq[:, seq], axis=1)
        if not np.array_equal(seq, seq[::-1]):
            prob_reverse = np.prod(sample_freq[:, seq[::-1]], axis=1)
            expected_prob[:, feature_idx] = (prob_forward + prob_reverse).astype(np.float32)
        else:
            expected_prob[:, feature_idx] = prob_forward.astype(np.float32)
    np.clip(expected_prob, 0.0, 1.0, out=expected_prob)
    return expected_prob


def estimate_enrichment_feature_variance(
    paths: np.ndarray,
    type_codes: np.ndarray,
    cells: pd.DataFrame,
    candidate: pd.DataFrame,
    n_cells: int,
    walks_per_cell: int,
    base: int,
    min_len: int,
    max_len: int,
    chunk_walks: int,
    position_stride: int,
    pseudocount: float,
) -> pd.DataFrame:
    require_numba_for_counting()
    if candidate.empty:
        return pd.DataFrame(
            columns=[
                "motif_key",
                "_selected_total",
                "_cell_prevalence",
                "_enrichment_mean",
                "_enrichment_variance",
            ]
        )

    selected_keys = np.sort(candidate["motif_key"].to_numpy(dtype=np.int64))
    n_features = selected_keys.size
    log(f"Estimating enrichment variance for all count-filtered motifs: features={n_features:,}")

    sample_codes, sample_freq = compute_sample_null_frequencies(cells, type_codes, base, pseudocount)
    expected_prob = compute_expected_probabilities_for_motifs(selected_keys, sample_freq, base)
    motif_lengths = np.asarray([len(decode_motif_key(int(key), int(base))) for key in selected_keys], dtype=np.int16)
    length_opportunities = compute_row_length_opportunities(
        paths,
        int(n_cells),
        int(walks_per_cell),
        int(min_len),
        int(max_len),
        int(position_stride),
    )
    length_index = np.clip(motif_lengths.astype(np.int64) - int(min_len), 0, length_opportunities.shape[1] - 1)

    feature_sum = np.zeros(n_features, dtype=np.float64)
    feature_sumsq = np.zeros(n_features, dtype=np.float64)
    observed_total = np.zeros(n_features, dtype=np.float64)
    cell_prevalence = np.zeros(n_features, dtype=np.int64)

    type_codes = np.asarray(type_codes, dtype=np.int16)
    n_walks = paths.shape[0]
    chunk_walks = int(chunk_walks)
    if int(walks_per_cell) > 0:
        chunk_walks = max(int(walks_per_cell), (chunk_walks // int(walks_per_cell)) * int(walks_per_cell))

    for start in range(0, n_walks, chunk_walks):
        end = min(start + chunk_walks, n_walks)
        type_chunk = paths_to_type_paths(paths[start:end], type_codes)
        rows_for_walks = (np.arange(start, end, dtype=np.int64) // int(walks_per_cell)).astype(np.int32)
        rr, cc, _chunk_opportunities = _selected_motif_events_chunk_numba(
            type_chunk,
            rows_for_walks,
            selected_keys,
            int(base),
            int(min_len),
            int(max_len),
            int(n_cells),
            int(position_stride),
        )
        if rr.size:
            data = np.ones(rr.shape[0], dtype=np.float32)
            chunk_matrix = sparse.coo_matrix((data, (rr, cc)), shape=(int(n_cells), n_features), dtype=np.float32).tocsr()
            chunk_matrix.eliminate_zeros()
            row_ids = np.repeat(np.arange(int(n_cells), dtype=np.int64), np.diff(chunk_matrix.indptr))
            col_ids = chunk_matrix.indices.astype(np.int64, copy=False)
            observed = chunk_matrix.data.astype(np.float64, copy=False)
            expected = length_opportunities[row_ids, length_index[col_ids]].astype(np.float64)
            expected *= expected_prob[sample_codes[row_ids], col_ids].astype(np.float64)
            values = np.log2((observed + float(pseudocount)) / (expected + float(pseudocount)))
            feature_sum += np.bincount(col_ids, weights=values, minlength=n_features)
            feature_sumsq += np.bincount(col_ids, weights=values * values, minlength=n_features)
            observed_total += np.bincount(col_ids, weights=observed, minlength=n_features)
            cell_prevalence += np.bincount(col_ids, minlength=n_features).astype(np.int64)
        done = start // chunk_walks + 1
        if done % 5 == 0 or end == n_walks:
            log(f"Enrichment variance scan processed walks {end:,}/{n_walks:,}")

    mean = feature_sum / max(int(n_cells), 1)
    variance = np.maximum(feature_sumsq / max(int(n_cells), 1) - mean * mean, 0.0)
    return pd.DataFrame(
        {
            "motif_key": selected_keys,
            "_selected_total": observed_total,
            "_cell_prevalence": cell_prevalence,
            "_enrichment_mean": mean,
            "_enrichment_variance": variance,
        }
    )


def compute_enrichment(
    paths: np.ndarray,
    type_codes: np.ndarray,
    cells: pd.DataFrame,
    selected_meta: pd.DataFrame,
    counts_matrix: sparse.csr_matrix,
    row_opportunities: np.ndarray,
    base: int,
    min_len: int,
    max_len: int,
    position_stride: int,
    n_perm: int,
    n_jobs: int,
    seed: int,
    pseudocount: float,
    motifs_dir: Path,
    features_dir: Path,
) -> sparse.csr_matrix:
    del row_opportunities, n_perm, n_jobs, seed
    log("Computing analytic null-model enrichment: sample-wise iid cell-type frequencies")
    selected_keys = selected_meta["motif_key"].to_numpy(dtype=np.int64)
    motif_lengths = selected_meta["motif_length"].to_numpy(dtype=np.int16)
    n_cells, n_features = counts_matrix.shape
    type_codes = np.asarray(type_codes, dtype=np.int16)
    n_types = int(base) - 1

    sample_codes = np.zeros(n_cells, dtype=np.int32)
    sample_freqs: list[np.ndarray] = []
    for sample_idx, (_, idx) in enumerate(cells.groupby("sample_id", sort=False).indices.items()):
        idx = np.asarray(idx, dtype=np.int64)
        sample_codes[idx] = sample_idx
        counts = np.bincount(type_codes[idx], minlength=n_types).astype(np.float64)
        freqs = (counts + float(pseudocount)) / (counts.sum() + float(pseudocount) * max(n_types, 1))
        sample_freqs.append(freqs)
    sample_freq = np.vstack(sample_freqs) if sample_freqs else np.zeros((0, n_types), dtype=np.float64)

    expected_prob = np.zeros((sample_freq.shape[0], n_features), dtype=np.float64)
    for feature_idx, key in enumerate(selected_keys):
        seq = np.asarray(decode_motif_key(int(key), int(base)), dtype=np.int64)
        if seq.size == 0:
            continue
        prob_forward = np.prod(sample_freq[:, seq], axis=1)
        if not np.array_equal(seq, seq[::-1]):
            prob_reverse = np.prod(sample_freq[:, seq[::-1]], axis=1)
            expected_prob[:, feature_idx] = prob_forward + prob_reverse
        else:
            expected_prob[:, feature_idx] = prob_forward
    expected_prob = np.clip(expected_prob, 0.0, 1.0)

    length_opportunities = compute_row_length_opportunities(paths, n_cells, paths.shape[0] // max(n_cells, 1), min_len, max_len, position_stride)
    length_index = np.clip(motif_lengths.astype(np.int64) - int(min_len), 0, length_opportunities.shape[1] - 1)

    row_ids = np.repeat(np.arange(n_cells, dtype=np.int64), np.diff(counts_matrix.indptr))
    col_ids = counts_matrix.indices.astype(np.int64, copy=False)
    observed = counts_matrix.data.astype(np.float64, copy=False)
    expected = length_opportunities[row_ids, length_index[col_ids]].astype(np.float64)
    expected *= expected_prob[sample_codes[row_ids], col_ids]
    log2_data = np.log2((observed + float(pseudocount)) / (expected + float(pseudocount))).astype(np.float32)
    enrich = sparse.csr_matrix((log2_data, counts_matrix.indices.copy(), counts_matrix.indptr.copy()), shape=counts_matrix.shape)
    sparse.save_npz(features_dir / "cell_selected_motif_log2_enrichment.npz", enrich)

    observed_global = np.asarray(counts_matrix.sum(axis=0)).ravel().astype(np.float64)
    expected_global = np.zeros(n_features, dtype=np.float64)
    for sample_idx in range(sample_freq.shape[0]):
        rows = sample_codes == sample_idx
        if np.any(rows):
            opp_by_length = length_opportunities[rows].sum(axis=0).astype(np.float64)
            expected_global += opp_by_length[length_index] * expected_prob[sample_idx]

    bg = selected_meta.copy()
    bg["observed_global_count"] = observed_global
    bg["analytic_expected_global_count"] = expected_global
    bg["expected_probability_mean"] = expected_prob.mean(axis=0) if expected_prob.size else np.zeros(n_features)
    bg["global_log2_enrichment"] = np.log2((observed_global + float(pseudocount)) / (expected_global + float(pseudocount)))
    bg["null_model"] = "sample_iid_celltype_frequency"
    bg.to_csv(motifs_dir / "selected_motif_analytic_background.tsv", sep="\t", index=False)
    return enrich


def plot_spatial_labels(cells: pd.DataFrame, labels: np.ndarray, out_stem: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
    unique = np.array(sorted(pd.unique(labels)))
    cmap = plt.get_cmap("tab20", max(len(unique), 1))
    point_size = max(0.15, min(7.0, 6000.0 / max(len(cells), 1)))
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    for i, lab in enumerate(unique):
        mask = labels == lab
        ax.scatter(cells.loc[mask, "x"], cells.loc[mask, "y"], s=point_size, linewidths=0, color=cmap(i), label=str(lab), rasterized=True)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, markerscale=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def MotifWalk(
    cell_table: str | Path,
    *,
    x_col: str = "x",
    y_col: str = "y",
    celltype_col: str = "cell_type",
    sample_col: str = "sample_id",
    cell_id_col: str | None = None,
    output_dir: str | Path = "cellmotif2domain_output",
    walk_length: int = 10,
    walks_per_cell: int = 100,
    n_perm: int = 50,
    n_jobs: int | None = None,
    random_seed: int = 42,
    motif_min_len: int = 3,
    motif_max_len: int | None = None,
    enrichment: bool = True,
    save_walks: bool = False,
    max_selected_motifs: int = 2000,
) -> Path:
    output_dir = Path(output_dir)
    dirs = ensure_dirs(output_dir)
    n_jobs = min(50, os.cpu_count() or 1) if n_jobs is None else max(1, int(n_jobs))
    motif_min_len = int(motif_min_len)
    requested_motif_max_len = max(motif_min_len, int(walk_length) // 2) if motif_max_len is None else int(motif_max_len)
    motif_max_len = min(requested_motif_max_len, int(walk_length), MAX_MOTIF_LEN)
    if motif_min_len < 1:
        raise ValueError("motif_min_len must be >= 1.")
    if requested_motif_max_len < motif_min_len:
        raise ValueError("motif_max_len must be >= motif_min_len.")
    if motif_min_len > MAX_MOTIF_LEN:
        raise ValueError(f"motif_min_len={motif_min_len} exceeds motif length cap {MAX_MOTIF_LEN}.")
    if requested_motif_max_len > motif_max_len:
        log(f"Capping motif_max_len from {requested_motif_max_len} to {motif_max_len} for motif counting.")
    position_stride = resolve_motif_window_stride(int(walk_length))
    base_pseudocount = 0.5
    enrichment = bool(enrichment)
    log(f"Motif feature mode: {'analytic_null_log2_enrichment' if enrichment else 'log2_counts'}")

    cells, id_to_type = prepare_cells(
        cell_table,
        x_col=x_col,
        y_col=y_col,
        celltype_col=celltype_col,
        sample_col=sample_col,
        cell_id_col=cell_id_col,
        output_dir=output_dir,
    )
    log(f"Cells retained for Cellmotif2domain: {len(cells):,}; cell types={len(id_to_type):,}")
    neighbors, distances, graph_summary = build_delaunay_graph(cells, edge_length_quantile=0.95, fallback_k=6)
    neighbors, distances = sort_neighbor_arrays(neighbors, distances)
    np.save(dirs["graphs"] / "spatial_delaunay_neighbors.npy", neighbors)
    np.save(dirs["graphs"] / "spatial_delaunay_distances.npy", distances)
    graph_summary.to_csv(dirs["graphs"] / "spatial_delaunay_graph_summary.tsv", sep="\t", index=False)

    effective_walks_per_cell = resolve_effective_walks_per_cell(int(walks_per_cell))
    log(
        "Generating seeded random self-avoiding walks: "
        f"walk_length={walk_length}, requested_walks_per_cell={walks_per_cell}, "
        f"effective_walks_per_cell={effective_walks_per_cell}, random_seed={random_seed}, "
        f"motif_window_stride={position_stride}"
    )
    paths = generate_random_walks(
        neighbors,
        distances,
        cells["x"].to_numpy(dtype=np.float64),
        cells["y"].to_numpy(dtype=np.float64),
        int(walk_length),
        int(effective_walks_per_cell),
        int(random_seed),
    )
    walks_file_name = f"cell_random_walks_L{walk_length}_P{effective_walks_per_cell}_S{int(random_seed)}.npy"
    if save_walks:
        np.save(dirs["walks"] / walks_file_name, paths)
        log(f"Saved random walks: outputs/walks/{walks_file_name}")
    else:
        walks_file_name = ""
        log("Random walks kept in memory only; not saving outputs/walks/*.npy")

    type_codes = cells["cell_type_id"].to_numpy(dtype=np.int16)
    base = len(id_to_type) + 1
    log(f"Counting candidate motifs: min_len={motif_min_len}, max_len={motif_max_len}, position_stride={position_stride}")
    global_counts = count_global_motifs(paths, type_codes, base, motif_min_len, motif_max_len, 250_000, n_jobs, position_stride)
    candidate = pd.DataFrame(global_counts.items(), columns=["motif_key", "total_count"])
    candidate["motif_key"] = candidate["motif_key"].astype(np.int64)
    candidate["total_count"] = candidate["total_count"].astype(np.int64)
    candidate["motif_length"] = candidate["motif_key"].map(lambda x: len(decode_motif_key(int(x), base))).astype(np.int16)
    candidate = candidate.sort_values(
        ["total_count", "motif_length", "motif_key"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    candidate.to_csv(dirs["motifs"] / f"motif_counts_L{motif_min_len}_L{motif_max_len}.tsv.gz", sep="\t", index=False, compression="gzip")

    min_total_count = max(5, min(50, int(math.ceil(len(cells) * effective_walks_per_cell * 0.001))))
    max_selected_motifs = max(1, int(max_selected_motifs))
    candidate = candidate.loc[candidate["total_count"] >= min_total_count].copy()
    if candidate.empty:
        raise RuntimeError(f"No motif passed min_total_count={min_total_count}; increase walks_per_cell or reduce motif filtering.")
    n_count_filtered_motifs = int(len(candidate))
    candidate.to_csv(
        dirs["motifs"] / f"motif_candidates_min_total_count_{min_total_count}.tsv.gz",
        sep="\t",
        index=False,
        compression="gzip",
    )
    log(f"Motifs passing min_total_count={min_total_count}: {n_count_filtered_motifs:,}")

    if enrichment:
        candidate = candidate.sort_values("motif_key", kind="mergesort").reset_index(drop=True)
        variance_stats = estimate_enrichment_feature_variance(
            paths,
            type_codes,
            cells,
            candidate,
            len(cells),
            int(effective_walks_per_cell),
            base,
            motif_min_len,
            motif_max_len,
            200_000,
            position_stride,
            base_pseudocount,
        )
        variance_stats.to_csv(dirs["motifs"] / "motif_enrichment_variance_all_count_filtered.tsv.gz", sep="\t", index=False, compression="gzip")
        selection_table = candidate.merge(variance_stats, on="motif_key", how="inner")
        min_cell_prevalence = max(1, math.ceil(0.005 * len(cells)))
        high_prevalence = selection_table.loc[selection_table["_cell_prevalence"] >= min_cell_prevalence].copy()
        if high_prevalence.empty:
            log(f"No motif passed min_cell_prevalence={min_cell_prevalence}; ranking all count-filtered motifs by enrichment variance.")
            high_prevalence = selection_table.copy()
        high_prevalence = high_prevalence.sort_values(
            ["_enrichment_variance", "_cell_prevalence", "_selected_total", "total_count", "motif_length", "motif_key"],
            ascending=[False, False, False, False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
        high_prevalence["enrichment_variance_rank"] = np.arange(1, len(high_prevalence) + 1, dtype=np.int64)
        selected_meta = high_prevalence.head(min(max_selected_motifs, len(high_prevalence))).copy()
        selected_meta.to_csv(dirs["motifs"] / "selected_motif_enrichment_variance_ranked.tsv", sep="\t", index=False)
        selected_meta = selected_meta.sort_values("motif_key", kind="mergesort").reset_index(drop=True)
        motif_selection_mode = "enrichment_variance_after_min_total_count"
    else:
        log("Count feature mode selected; using count-ranked motif selection for log2 count features.")
        candidate = candidate.sort_values(
            ["total_count", "motif_length", "motif_key"],
            ascending=[False, True, True],
            kind="mergesort",
        ).head(5000).sort_values("motif_key", kind="mergesort").reset_index(drop=True)
        motif_selection_mode = "count_ranked_after_min_total_count"
        selected_meta = candidate.copy()

    counts_matrix, row_opportunities = build_feature_matrix(
        paths,
        type_codes,
        selected_meta["motif_key"].to_numpy(dtype=np.int64),
        len(cells),
        int(effective_walks_per_cell),
        base,
        motif_min_len,
        motif_max_len,
        200_000,
        position_stride,
    )
    prevalence = np.asarray((counts_matrix > 0).sum(axis=0)).ravel()
    totals = np.asarray(counts_matrix.sum(axis=0)).ravel()
    selected_meta = selected_meta.reset_index(drop=True)
    selected_meta["_selected_total"] = totals.astype(np.float64)
    selected_meta["cell_prevalence"] = prevalence.astype(np.int64)
    selected_meta["motif_sequence"] = selected_meta["motif_key"].map(lambda x: motif_to_sequence(int(x), base, id_to_type))
    sparse.save_npz(dirs["features"] / "cell_selected_motif_counts.npz", counts_matrix)
    np.save(dirs["features"] / "cell_motif_opportunities.npy", row_opportunities)
    selected_meta.to_csv(dirs["motifs"] / "selected_motif_features.tsv", sep="\t", index=False)

    if enrichment:
        feature_matrix = compute_enrichment(
            paths,
            type_codes,
            cells,
            selected_meta,
            counts_matrix,
            row_opportunities,
            base,
            motif_min_len,
            motif_max_len,
            position_stride,
            int(n_perm),
            n_jobs,
            int(random_seed),
            base_pseudocount,
            dirs["motifs"],
            dirs["features"],
        )
        feature_matrix_name = "cell_selected_motif_log2_enrichment.npz"
    else:
        feature_matrix = compute_log2_counts(counts_matrix, dirs["features"])
        feature_matrix_name = "cell_selected_motif_log2_counts.npz"
    manifest = {
        "cell_table": str(cell_table),
        "n_cells": int(len(cells)),
        "n_cell_types": int(len(id_to_type)),
        "walk_length": int(walk_length),
        "walks_per_cell": int(effective_walks_per_cell),
        "requested_walks_per_cell": int(walks_per_cell),
        "path_generation_method": "seeded_random_self_avoiding_walks",
        "pathlets_per_cell": int(effective_walks_per_cell),
        "effective_walks_per_cell": int(effective_walks_per_cell),
        "random_walk_seed": int(random_seed),
        "save_walks": bool(save_walks),
        "walks_file": walks_file_name,
        "motif_window_stride": int(position_stride),
        "motif_min_len": motif_min_len,
        "motif_max_len": motif_max_len,
        "requested_motif_max_len": int(requested_motif_max_len),
        "max_motif_len": int(MAX_MOTIF_LEN),
        "n_perm": int(n_perm),
        "n_jobs": int(n_jobs),
        "enrichment": bool(enrichment),
        "enrichment_model": "sample_iid_analytic" if enrichment else "none",
        "motif_selection": motif_selection_mode,
        "min_total_count": int(min_total_count),
        "max_selected_motifs": int(max_selected_motifs),
        "n_count_filtered_motifs": int(n_count_filtered_motifs),
        "feature_matrix": feature_matrix_name,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"MotifWalk complete: features={feature_matrix.shape[1]:,}, output_dir={output_dir}")
    return output_dir




def stable_gmm_clustering(
    features: sparse.csr_matrix | np.ndarray,
    n_clusters: int,
    random_seed: int = 0,
    covariance_type: str = "diag",
    reg_covar: float | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    n_cells = int(features.shape[0])
    if n_cells < int(n_clusters):
        raise ValueError(f"GaussianMixture requires n_cells >= n_clusters, got {n_cells} < {n_clusters}.")
    if sparse.issparse(features):
        x = features.toarray()
    else:
        x = np.asarray(features)
    x = np.asarray(np.nan_to_num(x), dtype=np.float32, order="C")
    reg_covar_values = [float(reg_covar)] if reg_covar is not None else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    errors: list[str] = []
    model: GaussianMixture | None = None
    labels: np.ndarray | None = None
    used_reg_covar = float(reg_covar_values[-1])
    for attempt_idx, candidate_reg_covar in enumerate(reg_covar_values, start=1):
        model = GaussianMixture(
            n_components=int(n_clusters),
            covariance_type=str(covariance_type),
            random_state=int(random_seed),
            n_init=1,
            max_iter=120,
            tol=1e-3,
            reg_covar=float(candidate_reg_covar),
            init_params="k-means++",
        )
        try:
            if threadpool_limits is None:
                labels = model.fit_predict(x).astype(np.int16)
            else:
                with threadpool_limits(limits=1):
                    labels = model.fit_predict(x).astype(np.int16)
            used_reg_covar = float(candidate_reg_covar)
            if attempt_idx > 1:
                log(
                    "GaussianMixture clustering recovered after increasing reg_covar: "
                    f"covariance_type={covariance_type}, k={n_clusters}, reg_covar={used_reg_covar:g}"
                )
            break
        except ValueError as exc:
            errors.append(f"reg_covar={candidate_reg_covar:g}: {exc}")
            if attempt_idx == len(reg_covar_values):
                raise RuntimeError(
                    "GaussianMixture clustering failed for all reg_covar values. "
                    "This usually indicates collapsed components or too many domains for the current embedding. "
                    + " | ".join(errors)
                ) from exc
            log(
                "GaussianMixture clustering failed; retrying with larger reg_covar: "
                f"covariance_type={covariance_type}, k={n_clusters}, failed_reg_covar={candidate_reg_covar:g}, "
                f"next_reg_covar={reg_covar_values[attempt_idx]:g}"
            )
    assert model is not None and labels is not None
    diagnostics = pd.DataFrame(
        [
            {
                "method": f"GaussianMixture_{covariance_type}",
                "covariance_type": str(covariance_type),
                "random_seed": int(random_seed),
                "n_init": 1,
                "n_iter": int(getattr(model, "n_iter_", -1)),
                "converged": bool(getattr(model, "converged_", False)),
                "lower_bound": float(getattr(model, "lower_bound_", np.nan)),
                "bic": float(model.bic(x)),
                "aic": float(model.aic(x)),
                "reg_covar": float(used_reg_covar),
                "reg_covar_attempts": int(reg_covar_values.index(used_reg_covar) + 1),
                "reg_covar_retry_errors": " | ".join(errors),
                "inertia": np.nan,
                "batch_size": np.nan,
                "n_cells": n_cells,
            }
        ]
    )
    return labels, diagnostics

def stable_kmeans_clustering(
    features: sparse.csr_matrix | np.ndarray,
    n_clusters: int,
    batch_size: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    labels, diagnostics = stable_gmm_clustering(
        features,
        int(n_clusters),
        random_seed=0,
        covariance_type="diag",
    )
    diagnostics["compatibility_wrapper"] = "stable_kmeans_clustering"
    return labels, diagnostics

def pca_reduce_features(
    x: sparse.csr_matrix,
    n_components: int,
    output_file: Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    n_components = min(int(n_components), max(1, x.shape[0] - 1), max(1, x.shape[1]))
    log(
        "Running PCA on Cellmotif2domain enrichment matrix: "
        f"n_components={n_components}, dense_shape={x.shape[0]:,}x{x.shape[1]:,}"
    )
    start = time.perf_counter()
    dense = x.toarray().astype(np.float32, copy=False)
    if threadpool_limits is None:
        embedding = PCA(n_components=n_components, random_state=0).fit_transform(dense)
    else:
        with threadpool_limits(limits=1):
            embedding = PCA(n_components=n_components, random_state=0).fit_transform(dense)
    embedding = np.asarray(np.nan_to_num(embedding), dtype=np.float32, order="C")
    np.save(output_file, embedding)
    diagnostics = pd.DataFrame(
        [
            {
                "reduction": "PCA",
                "n_components": int(n_components),
                "elapsed_seconds": float(time.perf_counter() - start),
                "embedding_file": str(output_file),
            }
        ]
    )
    log(f"PCA complete: elapsed={diagnostics.loc[0, 'elapsed_seconds']:.2f}s, file={output_file}")
    return embedding, diagnostics


def DomainCall(
    motif_result: str | Path,
    *,
    n_domains: int,
    output_dir: str | Path | None = None,
    random_seed: int = 42,
    pca_components: int = 30,
) -> pd.DataFrame:
    motif_dir = Path(motif_result)
    output_dir = Path(output_dir) if output_dir is not None else motif_dir
    dirs = ensure_dirs(output_dir)
    cells = pd.read_csv(motif_dir / "metadata" / "spatial_cells.tsv.gz", sep="\t", low_memory=False)
    neighbors = np.load(motif_dir / "outputs" / "graphs" / "spatial_delaunay_neighbors.npy")
    manifest_file = motif_dir / "run_manifest.json"
    feature_matrix_name = "cell_selected_motif_log2_enrichment.npz"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        feature_matrix_name = manifest.get("feature_matrix", feature_matrix_name)
    x = sparse.load_npz(motif_dir / "outputs" / "features" / feature_matrix_name).tocsr()
    log(
        "Loaded Cellmotif2domain enrichment feature matrix: "
        f"file={feature_matrix_name}, shape={x.shape[0]:,}x{x.shape[1]:,}, nnz={x.nnz:,}"
    )
    embedding_file = dirs["features"] / "cellmotif2domain_pca_embedding.npy"
    embedding, reduction_diagnostics = pca_reduce_features(x, int(pca_components), embedding_file)
    reduction_file = dirs["features"] / "cellmotif2domain_reduction_diagnostics.tsv"
    reduction_diagnostics.to_csv(reduction_file, sep="\t", index=False)

    batch_size = min(8192, max(256, len(cells)))
    log(
        "Clustering Cellmotif2domain PCA embedding: "
        f"method=gmm_diag, k={n_domains}, cells={len(cells):,}, "
        f"dims={embedding.shape[1]}"
    )
    start = time.perf_counter()
    raw, cluster_diagnostics = stable_gmm_clustering(
        embedding,
        int(n_domains),
        random_seed=int(random_seed),
        covariance_type="diag",
    )
    cluster_file = dirs["domains"] / f"cellmotif2domain_cluster_diagnostics_k{n_domains}.tsv"
    cluster_diagnostics.to_csv(cluster_file, sep="\t", index=False)
    log(
        "Cellmotif2domain clustering complete: "
        f"elapsed={time.perf_counter() - start:.2f}s, "
        "method=gmm_diag, "
        f"diagnostics={cluster_file}"
    )
    log("Smoothing Cellmotif2domain labels: iterations=1")
    start = time.perf_counter()
    smoothed = smooth_labels_majority(raw, neighbors, int(n_domains), 1).astype(np.int16)
    log(f"Smoothing complete: elapsed={time.perf_counter() - start:.2f}s")
    out = cells[["cell_id", "sample_id", "x", "y", "cell_type"]].copy()
    for col in ["dataset_id", "true_domain", "true_domain_id"]:
        if col in cells.columns:
            out[col] = cells[col]
    out["cellmotif2domain_raw"] = raw
    out["cellmotif2domain_smoothed"] = smoothed
    out_file = dirs["domains"] / f"cellmotif2domain_domains_k{n_domains}.tsv.gz"
    log(f"Writing Cellmotif2domain domains: {out_file}")
    write_tsv_gz(out, out_file)
    log("Plotting Cellmotif2domain smoothed labels")
    plot_spatial_labels(cells, smoothed, dirs["figures"] / f"cellmotif2domain_smoothed_domain_k{n_domains}", f"Cellmotif2domain k={n_domains}")
    log(f"DomainCall complete: {out_file}")
    return out


def Cellmotif2domain(
    cell_table: str | Path,
    *,
    n_domains: int,
    x_col: str = "x",
    y_col: str = "y",
    celltype_col: str = "cell_type",
    sample_col: str = "sample_id",
    cell_id_col: str | None = None,
    output_dir: str | Path = "cellmotif2domain_output",
    walk_length: int = 10,
    walks_per_cell: int = 100,
    n_perm: int = 50,
    n_jobs: int | None = None,
    random_seed: int = 42,
    motif_min_len: int = 3,
    motif_max_len: int | None = None,
    enrichment: bool = True,
    save_walks: bool = False,
    max_selected_motifs: int = 2000,
    pca_components: int = 30,
) -> pd.DataFrame:
    motif_dir = MotifWalk(
        cell_table,
        x_col=x_col,
        y_col=y_col,
        celltype_col=celltype_col,
        sample_col=sample_col,
        cell_id_col=cell_id_col,
        output_dir=output_dir,
        walk_length=walk_length,
        walks_per_cell=walks_per_cell,
        n_perm=n_perm,
        n_jobs=n_jobs,
        random_seed=random_seed,
        motif_min_len=motif_min_len,
        motif_max_len=motif_max_len,
        enrichment=enrichment,
        save_walks=save_walks,
        max_selected_motifs=max_selected_motifs,
    )
    return DomainCall(
        motif_dir,
        n_domains=n_domains,
        random_seed=random_seed,
        pca_components=pca_components,
    )


# Backward-compatible alias for earlier internal scripts.
SpaMotifDomain = Cellmotif2domain
