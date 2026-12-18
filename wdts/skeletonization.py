"""Water-droplet skeletonization stage orchestrator (WDTS Stage 1).

Coordinates iterative droplet contraction, merging, DMST-guided growth,
evaporation, and entropy-based convergence as described in the WDTS paper.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from tqdm import tqdm

from wdts.droplet_model import (
    compute_shape_descriptors,
    create_contraction_objective,
    downsample_if_needed,
    estimate_tree_base_geometry,
    initialize_droplets,
    merge_droplets,
    update_droplet_masses,
)
from wdts.entropy_growth import (
    build_tree_growth_graph,
    compute_entropy_metric,
    evaporate_droplets,
    has_converged,
    reconstruct_skeleton_topology,
    save_entropy_plot,
    select_skeleton_points,
)
from wdts.io import PathLike, load_point_cloud, save_skeleton


class SkeletonizationConfig:
    """Configuration for water-droplet contraction and entropy reduction.

    Tree geometry is normally estimated automatically by
    :func:`run_skeletonization`; constructor arguments remain available for
    callers invoking :func:`contract_water_droplets` directly on arrays.
    """

    def __init__(self, tree_root=None, base_radius=None, max_radius=None):
        base_radius = 0.0 if base_radius is None else float(base_radius)
        self.gamma = 0.2
        self.base_radius = base_radius
        self.max_iterations = 5
        self.min_neighbors = 3
        self.density_factor = 2.0
        self.tree_root = tree_root
        self.tree_growth_start_iteration = 3
        self.max_radius = 0.0 if max_radius is None else float(max_radius)
        self.convergence_tolerance = 0.0001
        self.entropy_linearity_weight = 0.99
        self.entropy_planarity_weight = 0.01
        self.topology_neighbor_count = 20
        self.topology_alpha = 0.5
        self.topology_beta = 0.5
        self.w_mass = 0.1
        self.w_ldi = 0.1
        self.w_pdi = -0.1
        self.w_sdi = -0.1
        self.save_intermediate_results = False

    def set_tree_geometry(self, tree_root, base_radius, max_radius) -> None:
        """Update geometry-dependent values after estimating the tree base."""
        self.tree_root = np.asarray(tree_root, dtype=float)
        self.base_radius = float(base_radius)
        self.max_radius = float(max_radius)


@dataclass
class SkeletonizationResult:
    """Outputs produced by :func:`run_skeletonization`."""

    points: np.ndarray
    edges: np.ndarray
    input_path: Path
    output_directory: Path
    points_path: Path
    skeleton_path: Path


def contract_water_droplets(point_cloud, parameters, savepath, tree_name):
    """Run contraction, merging, DMST-guided growth, and evaporation on an XYZ array.

    In-place point updates are intentionally performed sequentially so later
    droplets in an iteration observe coordinates already updated for earlier
    droplets, matching the published paper implementation.
    """
    if (
        parameters.tree_root is None
        or parameters.base_radius <= 0
        or parameters.max_radius <= 0
    ):
        raise ValueError("Tree geometry must be set before droplet contraction.")
    if not 0.0 <= parameters.gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1.")
    if parameters.tree_growth_start_iteration < 1:
        raise ValueError("tree_growth_start_iteration must be at least 1.")
    if parameters.max_iterations < parameters.tree_growth_start_iteration:
        raise ValueError("max_iterations must reach tree_growth_start_iteration.")
    if parameters.topology_neighbor_count < 1:
        raise ValueError("topology_neighbor_count must be at least 1.")

    masses, initial_radii, ldi, pdi, sdi = initialize_droplets(point_cloud, parameters)
    droplet_state = np.column_stack((point_cloud, masses, initial_radii, ldi, pdi, sdi))
    previous_entropy = None
    entropy_history = []
    completed_iterations = []
    skeleton_points = None
    skeleton_edges = None

    for iteration_index in range(parameters.max_iterations):
        iteration_number = iteration_index + 1
        print(f"Water-droplet contraction, iteration {iteration_number}")
        droplet_tree = cKDTree(droplet_state[:, :3])
        neighbors_list = [
            droplet_tree.query_ball_point(droplet_state[i, :3], droplet_state[i, 4])
            for i in range(len(droplet_state))
        ]

        for droplet_index in tqdm(range(len(droplet_state)), desc="Droplet index"):
            neighbors = [
                index for index in neighbors_list[droplet_index] if index != droplet_index
            ]
            if len(neighbors) < 3:
                droplet_state[droplet_index, 5] = 0.5
                droplet_state[droplet_index, 6] = 0.0
                droplet_state[droplet_index, 4] = 0.0
                droplet_state[droplet_index, 7] = 0.0
                continue

            neighbor_points = droplet_state[neighbors, :3]
            neighbor_masses = droplet_state[neighbors, 3]
            objective, fallback_position = create_contraction_objective(
                neighbor_points=neighbor_points,
                gamma=parameters.gamma,
                masses=neighbor_masses,
            )
            optimization = minimize(
                objective,
                droplet_state[droplet_index, :3],
                method="L-BFGS-B",
            )

            if optimization.success:
                droplet_state[droplet_index, :3] = optimization.x
                ldi_value, pdi_value, sdi_value = compute_shape_descriptors(
                    neighbor_points
                )
            else:
                droplet_state[droplet_index, :3] = fallback_position
                ldi_value, pdi_value, sdi_value = 0.0, 0.0, 1.0

            droplet_state[droplet_index, 5:8] = (ldi_value, pdi_value, sdi_value)
            droplet_state[droplet_index, 4] *= 2 * (1 - ldi_value + pdi_value + sdi_value)

        droplet_state = update_droplet_masses(droplet_state, parameters)
        droplet_state = merge_droplets(droplet_state)

        if parameters.save_intermediate_results:
            iteration_path = (
                Path(savepath) / tree_name / f"droplets_iteration_{iteration_number}.txt"
            )
            iteration_path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(
                str(iteration_path),
                droplet_state,
                fmt="%.6f",
                header="X Y Z mass radius LDI PDI SDI",
                delimiter=" ",
                comments="",
            )

        if iteration_number >= parameters.tree_growth_start_iteration:
            paths, points_with_attributes, root_index, _ = build_tree_growth_graph(
                droplet_state[:, :3], parameters, parameters.tree_root, droplet_state
            )
            skeleton_points = select_skeleton_points(
                points_with_attributes,
                parameters,
                paths,
                root_index,
            )
            skeleton_edges = reconstruct_skeleton_topology(parameters, skeleton_points)

            if parameters.save_intermediate_results:
                points_path = (
                    Path(savepath)
                    / tree_name
                    / f"skeleton_points_iteration_{iteration_number}.txt"
                )
                points_path.parent.mkdir(parents=True, exist_ok=True)
                np.savetxt(
                    str(points_path),
                    skeleton_points,
                    fmt="%.6f",
                    header="X Y Z path_length location branch_id LDI PDI SDI mass",
                    delimiter=" ",
                    comments="",
                )

            if skeleton_edges is not None and len(skeleton_edges) > 0:
                droplet_state, _ = evaporate_droplets(
                    droplet_state,
                    skeleton_points,
                    skeleton_edges,
                    parameters,
                    savepath,
                    tree_name,
                    iteration_number,
                )

        current_entropy = compute_entropy_metric(
            droplet_state[:, 5],
            droplet_state[:, 6],
            droplet_state[:, 7],
            alpha=parameters.entropy_linearity_weight,
            beta=parameters.entropy_planarity_weight,
        )
        entropy_history.append(current_entropy)
        completed_iterations.append(iteration_number)

        converged = has_converged(
            prev_entropy=previous_entropy,
            curr_entropy=current_entropy,
            iteration=iteration_number,
            tree_grow_thresh=parameters.tree_growth_start_iteration,
            delta=parameters.convergence_tolerance,
            max_iterations=parameters.max_iterations,
        )
        if parameters.save_intermediate_results:
            save_entropy_plot(entropy_history, completed_iterations, savepath, tree_name)
        if converged:
            break
        previous_entropy = current_entropy

    if skeleton_points is None or skeleton_edges is None:
        raise RuntimeError(
            "Skeleton topology was not produced by the configured iterations."
        )
    return skeleton_points, skeleton_edges


def run_skeletonization(
    input_path: PathLike,
    output_dir: PathLike = "results",
    gamma: Optional[float] = None,
    tree_id: Optional[str] = None,
    config: Optional[SkeletonizationConfig] = None,
    downsample_threshold: int = 15000,
    voxel_size_divisor: float = 70.0,
) -> SkeletonizationResult:
    """Skeletonize one TLS tree point cloud and write initial skeleton outputs."""
    started_at = time.perf_counter()
    input_path = Path(input_path)
    tree_id = tree_id or input_path.stem
    output_directory = Path(output_dir) / tree_id

    point_cloud = load_point_cloud(input_path)
    base_radius, max_radius, tree_root = estimate_tree_base_geometry(point_cloud)
    if (
        tree_root is None
        or base_radius is None
        or max_radius is None
        or base_radius <= 0
        or max_radius <= 0
    ):
        raise ValueError(f"Could not estimate valid base geometry for {input_path}.")

    point_cloud = downsample_if_needed(
        point_cloud,
        base_radius=base_radius,
        threshold=downsample_threshold,
        voxel_size_divisor=voxel_size_divisor,
    )
    if config is None:
        config = SkeletonizationConfig()
        if gamma is None:
            gamma = 0.1
    else:
        config = deepcopy(config)
    config.set_tree_geometry(tree_root, base_radius, max_radius)
    if gamma is not None:
        config.gamma = float(gamma)
    if not 0.0 <= config.gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1.")

    skeleton_path = output_directory / "initial_skeleton.ply"
    points_path = output_directory / "initial_skeleton_points.txt"
    skeleton_points, skeleton_edges = contract_water_droplets(
        point_cloud,
        config,
        Path(output_dir),
        tree_id,
    )

    output_directory.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        str(points_path),
        skeleton_points,
        fmt="%.6f",
        header="X Y Z path_length location branch_id LDI PDI SDI mass",
        delimiter=" ",
        comments="",
    )
    save_skeleton(skeleton_path, skeleton_points, skeleton_edges)
    elapsed = time.perf_counter() - started_at
    print(
        f"Skeletonization completed for {tree_id}: {len(skeleton_points)} points "
        f"in {elapsed:.2f} seconds."
    )
    return SkeletonizationResult(
        points=skeleton_points,
        edges=skeleton_edges,
        input_path=input_path,
        output_directory=output_directory,
        points_path=points_path,
        skeleton_path=skeleton_path,
    )
