"""Water-droplet physical model primitives for WDTS Stage 1 (a-c).

Implements:
- Tree base radius and root point estimation from the lowest 0.2 m slice
- Adaptive voxel downsampling for dense TLS point clouds
- Local PCA shape descriptors (LDI, PDI, SDI)
- Initial water droplet state (mass, adaptive search radius, descriptors)
- Mass-weighted Huber + radial-variance contraction objective
- Density/linearity-driven droplet mass update and droplet merging
"""

from __future__ import annotations

import warnings

import numpy as np
import open3d as o3d
from scipy.optimize import minimize
from scipy.spatial import KDTree, cKDTree
from sklearn.decomposition import PCA


def downsample_if_needed(
    point_cloud: np.ndarray,
    base_radius: float,
    threshold: int = 15000,
    voxel_size_divisor: float = 40.0,
) -> np.ndarray:
    """Voxel-downsample dense inputs while leaving smaller trees unchanged."""
    if len(point_cloud) > threshold:
        print(
            f"Point count is {len(point_cloud)}, exceeding {threshold}. "
            "Starting voxel downsampling..."
        )
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)
        voxel_size = base_radius / voxel_size_divisor
        print(f"Voxel size used: {voxel_size:.4f}")
        downsampled_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        processed_point_cloud = np.asarray(downsampled_pcd.points)
        print(f"Downsampling completed. New point count: {len(processed_point_cloud)}")
        return processed_point_cloud

    print(
        f"Point count is {len(point_cloud)}, not exceeding {threshold}. "
        "Skipping downsampling."
    )
    return point_cloud


def estimate_tree_base_geometry(points: np.ndarray, gamma: float = 0.9):
    """Estimate mean/max base radius and root coordinate from the lowest 0.2 m slice."""
    print(
        "Fitting the point cloud within 0.2 m above the minimum Z "
        "to estimate the root point and radius."
    )
    points = points[points[:, 2].argsort()]
    min_z = np.min(points[:, 2])
    z_threshold = min_z + 0.2
    bottom_points = points[points[:, 2] <= z_threshold, :]
    print(
        f"Total points: {points.shape[0]}, bottom points within Z range "
        f"[{min_z:.2f}, {z_threshold:.2f}]: {bottom_points.shape[0]}"
    )

    if bottom_points.shape[0] > 0:
        min_x, max_x = np.quantile(bottom_points[:, 0], [0.01, 0.99])
        min_y, max_y = np.quantile(bottom_points[:, 1], [0.01, 0.99])
        min_z_q, max_z_q = np.quantile(bottom_points[:, 2], [0.01, 0.99])
        select_mask = (
            (bottom_points[:, 0] >= min_x)
            & (bottom_points[:, 0] <= max_x)
            & (bottom_points[:, 1] >= min_y)
            & (bottom_points[:, 1] <= max_y)
            & (bottom_points[:, 2] >= min_z_q)
            & (bottom_points[:, 2] <= max_z_q)
        )
        bottom_points = bottom_points[select_mask]
        print(f"Remaining bottom points after outlier filtering: {bottom_points.shape[0]}")
    else:
        print(
            "Warning: No points found within the selected Z range. "
            "Try relaxing the range."
        )
        return None, None, None

    if bottom_points.shape[0] < 3:
        print("Error: Fewer than 3 valid bottom points. Cannot determine the center point.")
        return None, None, None

    def create_normalized_objective(points_2d, initial_center, gamma_val):
        initial_distances = np.linalg.norm(points_2d - initial_center, axis=1)
        scale_sum = np.sum(initial_distances)
        scale_variance = np.sum((initial_distances - np.mean(initial_distances)) ** 2)
        if scale_sum == 0:
            scale_sum = 1
        if scale_variance == 0:
            scale_variance = 1

        def objective_func(center):
            distances = np.linalg.norm(points_2d - center, axis=1)
            d_mean = np.mean(distances)
            distance_sum = np.sum(distances)
            distance_variance_sum = np.sum((d_mean - distances) ** 2)
            normalized_sum = distance_sum / scale_sum
            normalized_variance = distance_variance_sum / scale_variance
            return (1 - gamma_val + 0.01) * normalized_sum + gamma_val * normalized_variance

        return objective_func

    initial_center = np.array([np.mean(bottom_points[:, 0]), np.mean(bottom_points[:, 1])])
    objective_for_optimizer = create_normalized_objective(
        bottom_points[:, :2], initial_center, gamma
    )
    result = minimize(objective_for_optimizer, initial_center, method="Nelder-Mead")

    opt_center = result.x
    min_z = np.min(bottom_points[:, 2])
    tree_root = [opt_center[0], opt_center[1], min_z]
    final_distances = np.linalg.norm(bottom_points[:, :2] - opt_center, axis=1)
    radius = np.mean(final_distances)
    max_radius = np.max(final_distances)

    if radius < 0.00001 or radius > 1000 or max_radius < 0.00001 or max_radius > 1000:
        return 0.0001, max_radius, tree_root

    return radius, max_radius, tree_root


def compute_shape_descriptors(neighbor_points):
    """Return local linearity, planarity, and scattering descriptors (LDI, PDI, SDI)."""
    if len(neighbor_points) < 3:
        return 0.0, 0.0, 1.0
    neighbor_points_arr = np.asanyarray(neighbor_points)
    if np.all(
        np.allclose(neighbor_points_arr, neighbor_points_arr[0, :], rtol=1e-5, atol=1e-8)
    ):
        return 0.0, 0.0, 0.0
    pca = PCA(n_components=3)
    try:
        pca.fit(neighbor_points_arr)
    except ValueError:
        return 0.0, 0.0, 0.0
    eigenvalues = pca.explained_variance_
    total = np.sum(eigenvalues)
    l1, l2, l3 = eigenvalues[0], eigenvalues[1], eigenvalues[2]
    if total < 1e-9:
        return 0.0, 0.0, 0.0
    ldi = (l1 - l2) / l1
    pdi = (l2 - l3) / l1
    sdi = l3 / l1
    return ldi, pdi, sdi


def initialize_droplets(point_cloud: np.ndarray, parameters):
    """Initialize water droplet mass, search radius, and PCA shape descriptors."""
    kdt = cKDTree(point_cloud)
    num_points = len(point_cloud)
    k_neighbors = min(3, num_points)
    if k_neighbors > 1:
        distances, _ = kdt.query(point_cloud, k=k_neighbors)
        mean_distances = np.mean(distances[:, 1:], axis=1)
        r_search = np.sqrt(mean_distances)
    else:
        r_search = np.zeros(num_points)

    masses = np.zeros(num_points)
    radii = np.zeros(num_points)
    neighbor_counts = np.zeros(num_points)
    ldi = np.zeros(num_points)
    pdi = np.zeros(num_points)
    sdi = np.zeros(num_points)

    for i in range(num_points):
        neighbors = kdt.query_ball_point(point_cloud[i], r_search[i])
        neighbors = [n for n in neighbors if n != i]
        if not neighbors:
            radii[i] = r_search[i]
            masses[i] = 1.0
            neighbor_counts[i] = 0
            ldi[i] = 1.0
            pdi[i] = 0
            sdi[i] = 0
            continue
        neighbor_points = point_cloud[neighbors]
        neighbor_counts[i] = len(neighbors)
        h_i = np.sqrt(
            np.sum((neighbor_points.max(axis=0) - neighbor_points.min(axis=0)) ** 2)
        )
        radii[i] = h_i / 2
        ldi[i], pdi[i], sdi[i] = compute_shape_descriptors(neighbor_points)

    min_neighbors = np.min(neighbor_counts)
    max_neighbors = np.max(neighbor_counts)
    if max_neighbors == min_neighbors:
        masses[:] = 1 + parameters.density_factor / 2
    else:
        normalized_counts = (neighbor_counts - min_neighbors) / (
            max_neighbors - min_neighbors
        )
        masses = 1 + parameters.density_factor * normalized_counts

    return masses, radii, ldi, pdi, sdi


def create_contraction_objective(neighbor_points: np.ndarray, masses: np.ndarray, gamma: float):
    """Build the mass-weighted robust Huber + radial-variance contraction objective."""
    def _huber_loss(error_vectors, delta_val):
        abs_error = np.abs(error_vectors)
        return np.where(
            abs_error <= delta_val,
            0.5 * error_vectors ** 2,
            delta_val * abs_error - 0.5 * delta_val ** 2,
        )

    def compute_mad(data):
        flat_data = np.asarray(data).flatten()
        median = np.median(flat_data)
        abs_dev = np.abs(flat_data - median)
        return np.median(abs_dev)

    if neighbor_points.shape[0] == 0:
        return lambda p_i: 0, np.zeros(neighbor_points.shape[1])

    mass_sum = np.sum(masses)
    if mass_sum == 0:
        mass_sum = 1e-10
    initial_p_i = np.sum(neighbor_points * masses[:, np.newaxis], axis=0) / mass_sum
    initial_errors = neighbor_points - initial_p_i
    mad = compute_mad(initial_errors)
    delta = 1.345 * mad
    if delta == 0:
        delta = 1e-4

    initial_huber = _huber_loss(initial_errors, delta)
    masses_reshaped = np.maximum(masses[:, np.newaxis], 1e-10)
    scale_huber = np.sum(initial_huber / masses_reshaped)
    initial_distances_l2 = np.linalg.norm(neighbor_points - initial_p_i, axis=1)
    weighted_distances = initial_distances_l2 * masses
    mean_weighted_distance = np.sum(weighted_distances) / mass_sum
    scale_variance = np.sum(masses * (initial_distances_l2 - mean_weighted_distance) ** 2)

    if scale_huber == 0:
        scale_huber = 1
    if scale_variance == 0:
        scale_variance = 1

    def objective_function(p_i):
        errors = neighbor_points - p_i
        huber_loss = _huber_loss(errors, delta)
        weighted_huber_sum = np.sum(huber_loss / masses_reshaped)
        l2_distances = np.linalg.norm(neighbor_points - p_i, axis=1)
        weighted_l2_distances = l2_distances * masses
        d_mean = np.sum(weighted_l2_distances) / mass_sum
        distance_variance_sum = np.sum(masses * (l2_distances - d_mean) ** 2)
        normalized_huber = weighted_huber_sum / scale_huber
        normalized_variance = distance_variance_sum / scale_variance
        weight_sum = 1 - gamma
        return weight_sum * normalized_huber + gamma * normalized_variance

    return objective_function, initial_p_i


def update_droplet_masses(droplet_state: np.ndarray, parameters) -> np.ndarray:
    """Update droplet masses from local density and linearity (LDI)."""
    num_particles = len(droplet_state)
    if num_particles == 0:
        return droplet_state
    positions = droplet_state[:, :3]
    radii = droplet_state[:, 4]
    kdtree = KDTree(positions)
    neighbors_indices_with_self = kdtree.query_ball_point(
        positions, radii, return_sorted=True
    )
    vlen = np.frompyfunc(len, 1, 1)
    neighbor_counts = vlen(neighbors_indices_with_self).astype(int) - 1
    ldi = droplet_state[:, 5]
    mask_isolated = neighbor_counts < 3
    mask_normal = ~mask_isolated
    droplet_state[mask_isolated, 3] = 1.0
    if np.any(mask_normal):
        normal_counts = neighbor_counts[mask_normal]
        min_neighbors = np.min(normal_counts)
        max_neighbors = np.max(normal_counts)
        normal_ldi = ldi[mask_normal]
        if max_neighbors == min_neighbors:
            new_mass = 1 + parameters.density_factor / 2 * normal_ldi
        else:
            normalized_counts = (normal_counts - min_neighbors) / (
                max_neighbors - min_neighbors
            )
            new_mass = 1 + parameters.density_factor * normalized_counts * normal_ldi
        droplet_state[mask_normal, 3] = new_mass
    return droplet_state


def merge_droplets(
    droplet_state: np.ndarray,
    k: float = 0.0001,
    new_search_radius_method: str = "average",
    kdt=None,
) -> np.ndarray:
    """Merge overlapping droplets while conserving combined mass."""
    if droplet_state is None or droplet_state.shape[0] < 2:
        return droplet_state
    if droplet_state.shape[1] <= 3:
        warnings.warn("Droplet state is missing mass data; returning it unchanged.")
        return droplet_state

    masses = np.maximum(droplet_state[:, 3], 0)
    points = droplet_state[:, :3]
    if kdt is None:
        try:
            kdt = cKDTree(points.astype(float))
        except Exception:
            return droplet_state

    max_mass = np.max(masses)
    if max_mass <= 0:
        return droplet_state

    proxy_radius = np.power(masses, 1 / 3)
    max_proxy_radius = np.max(proxy_radius)
    search_epsilon = max(2.0 * k * max_proxy_radius * 1.1, 1e-9)

    try:
        potential_pairs = kdt.query_pairs(r=search_epsilon, output_type="set")
    except Exception:
        return droplet_state

    merged_away_indices = set()
    merge_map = {i: i for i in range(len(droplet_state))}
    merged_state = droplet_state.copy()
    current_proxy_radius = proxy_radius.copy()
    current_mass = masses.copy()
    sorted_pairs = sorted(list(potential_pairs))

    for i, j in sorted_pairs:
        target_i = merge_map[i]
        target_j = merge_map[j]
        if (
            target_i == target_j
            or target_i in merged_away_indices
            or target_j in merged_away_indices
        ):
            continue
        if target_i > target_j:
            target_i, target_j = target_j, target_i

        pos_i, pos_j = merged_state[target_i, :3], merged_state[target_j, :3]
        m_i, m_j = current_mass[target_i], current_mass[target_j]
        pr_i, pr_j = current_proxy_radius[target_i], current_proxy_radius[target_j]
        dist_sq = np.sum((pos_i - pos_j) ** 2)
        fuse_thresh_dist_sq = (k * (pr_i + pr_j)) ** 2

        if dist_sq < fuse_thresh_dist_sq:
            total_mass = m_i + m_j
            if total_mass > 1e-12:
                merged_state[target_i, :3] = (m_i * pos_i + m_j * pos_j) / total_mass
            elif m_i > 1e-12:
                merged_state[target_i, :3] = pos_i
            elif m_j > 1e-12:
                merged_state[target_i, :3] = pos_j
            else:
                merged_state[target_i, :3] = (pos_i + pos_j) / 2.0

            merged_state[target_i, 3] = total_mass
            current_mass[target_i] = total_mass
            current_proxy_radius[target_i] = np.power(max(0, total_mass), 1 / 3)
            s_i_orig = merged_state[target_i, 4]
            s_j_orig = merged_state[target_j, 4]
            if new_search_radius_method == "max":
                merged_state[target_i, 4] = max(s_i_orig, s_j_orig)
            elif new_search_radius_method == "min":
                merged_state[target_i, 4] = min(s_i_orig, s_j_orig)
            elif new_search_radius_method == "average":
                merged_state[target_i, 4] = (s_i_orig + s_j_orig) / 2.0
            elif new_search_radius_method == "weighted_average":
                if total_mass > 1e-12:
                    merged_state[target_i, 4] = (
                        m_i * s_i_orig + m_j * s_j_orig
                    ) / total_mass
                else:
                    merged_state[target_i, 4] = max(s_i_orig, s_j_orig)
            else:
                merged_state[target_i, 4] = max(s_i_orig, s_j_orig)

            if merged_state.shape[1] >= 8:
                ldi_i, pdi_i, sdi_i = merged_state[target_i, 5:8]
                ldi_j, pdi_j, sdi_j = merged_state[target_j, 5:8]
                merged_state[target_i, 5] = (ldi_i + ldi_j) / 2.0
                merged_state[target_i, 6] = (pdi_i + pdi_j) / 2.0
                merged_state[target_i, 7] = (sdi_i + sdi_j) / 2.0

            merged_away_indices.add(target_j)
            keys_to_update = [
                k_map for k_map, v_map in merge_map.items() if v_map == target_j
            ]
            for k_map in keys_to_update:
                merge_map[k_map] = target_i
            merge_map[j] = target_i
            current_mass[target_j] = 0
            current_proxy_radius[target_j] = 0

    if merged_away_indices:
        keep_mask = np.ones(len(merged_state), dtype=bool)
        keep_mask[list(merged_away_indices)] = False
        return merged_state[keep_mask]
    return merged_state
