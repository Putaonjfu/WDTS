"""Unified point-cloud and skeleton I/O helpers for WDTS."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import numpy as np
import open3d as o3d
import pandas as pd

PathLike = Union[str, os.PathLike]


def _validate_xyz_points(
    points: np.ndarray,
    *,
    path: Path,
    data_name: str,
    minimum_points: int,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            f"{data_name} must provide exactly three selected xyz columns: {path}"
        )
    if len(points) < minimum_points:
        raise ValueError(
            f"{data_name} must contain at least {minimum_points} points; "
            f"found {len(points)}: {path}"
        )
    if not np.all(np.isfinite(points)):
        raise ValueError(
            f"{data_name} contains NaN or infinite xyz coordinates: {path}"
        )
    return points


def _load_xyz_text(
    filepath: PathLike,
    *,
    data_name: str,
    minimum_points: int,
) -> np.ndarray:
    """Read the first three numeric columns from a delimited text file.

    The first non-comment row may either be data or an optional ``x y z``
    header, preserving all data points in headerless files.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"{data_name} file does not exist: {path}")

    try:
        table = pd.read_csv(
            path,
            sep=r"[\s,;]+",
            comment="#",
            header=None,
            engine="python",
        )
    except Exception as exc:
        raise ValueError(f"Failed to parse {data_name} file '{path}': {exc}") from exc

    if table.shape[1] < 3:
        raise ValueError(
            f"{data_name} file must contain at least three columns (x, y, z): {path}"
        )

    xyz = table.iloc[:, :3].apply(pd.to_numeric, errors="coerce")
    valid_rows = xyz.notna().all(axis=1).to_numpy()
    invalid_rows = np.flatnonzero(~valid_rows)
    if len(invalid_rows) > 0:
        header = [str(value).strip().lower() for value in table.iloc[0, :3]]
        has_xyz_header = int(invalid_rows[0]) == 0 and header == ["x", "y", "z"]
        invalid_data_rows = (
            invalid_rows[invalid_rows != 0] if has_xyz_header else invalid_rows
        )
        if not has_xyz_header or len(invalid_data_rows) > 0:
            bad_row = int(invalid_data_rows[0]) + 1
            raise ValueError(
                f"{data_name} contains invalid xyz data at parsed row {bad_row}; "
                f"only one optional x/y/z header is allowed: {path}"
            )

    points = xyz.loc[valid_rows].to_numpy(dtype=np.float64)
    return _validate_xyz_points(
        points,
        path=path,
        data_name=data_name,
        minimum_points=minimum_points,
    )


def load_point_cloud(input_path: PathLike) -> np.ndarray:
    """Load TLS XYZ points from a text, CSV, XYZ, PLY, or PCD file."""
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Point-cloud file does not exist: {path}")

    if path.suffix.lower() in {".ply", ".pcd"}:
        point_cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(point_cloud.points, dtype=np.float64)
        return _validate_xyz_points(
            points,
            path=path,
            data_name="TLS point cloud",
            minimum_points=3,
        )
    return _load_xyz_text(path, data_name="TLS point cloud", minimum_points=3)


load_tls_point_cloud = load_point_cloud


def load_skeleton(filepath: PathLike) -> np.ndarray:
    """Load skeleton vertices from a TXT, CSV, or PLY file."""
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix in {".txt", ".csv"}:
        return _load_xyz_text(path, data_name="Skeleton", minimum_points=2)
    if suffix != ".ply":
        raise ValueError(
            f"Unsupported skeleton format '{path.suffix}'. Use .txt, .csv, or .ply: {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Skeleton file does not exist: {path}")

    line_set = o3d.io.read_line_set(str(path))
    points = np.asarray(line_set.points, dtype=np.float64)
    if len(points) == 0:
        point_cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(point_cloud.points, dtype=np.float64)
    return _validate_xyz_points(
        points,
        path=path,
        data_name="Skeleton",
        minimum_points=2,
    )


def save_skeleton(
    filepath: PathLike,
    points: np.ndarray,
    edges: np.ndarray,
) -> Path:
    """Write skeleton vertices and indexed edges as an ASCII PLY line set."""
    if points is None or len(points) == 0:
        raise ValueError("Cannot save an empty skeleton point array.")
    if edges is None:
        raise ValueError("Cannot save a skeleton without an edge array.")

    path = Path(filepath)
    if path.suffix.lower() != ".ply":
        raise ValueError(f"Skeleton output path must use the .ply extension: {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(np.asarray(points)[:, :3]),
        lines=o3d.utility.Vector2iVector(np.asarray(edges, dtype=int)),
    )
    if not o3d.io.write_line_set(str(path), line_set, write_ascii=True):
        raise OSError(f"Failed to write skeleton: {path}")
    return path
