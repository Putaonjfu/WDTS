"""DMST-guided growth, evaporation, and entropy reduction for WDTS Stage 1 (d-e).

Implements:
- Hybrid local/global Delaunay undirected graph construction & DMST-guided growth
- Spatial competition for ordered skeleton point selection
- Root-guided k-NN skeleton topology reconstruction
- Feature-adaptive water droplet evaporation
- KDE-transformed skeleton entropy metric, convergence check, and diagnostic plot
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import heapq
import os

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.spatial import Delaunay, KDTree, cKDTree
from sklearn.neighbors import KernelDensity
from tqdm import tqdm


def build_tree_growth_graph(point_cloud, parameters, tree_root, droplet_matrix):
    """Build the feature-weighted hybrid Delaunay graph and DMST-guided growth paths."""
    def update_path_attributes(path, path_attributes):
        path_length = len(path)
        if path_length == 0:
            return
        path_indices = np.array(path)
        path_positions = np.linspace(1, path_length, path_length)
        np.add.at(path_attributes, (path_indices, 0), 1)
        selected_offsets = np.where(path_attributes[path_indices, 1] < path_length)[0]
        if selected_offsets.size > 0:
            selected_indices = path_indices[selected_offsets]
            path_attributes[selected_indices, 1] = path_length
            path_attributes[selected_indices, 2] = path_positions[selected_offsets]

    def extract_paths(predecessors, root_idx):
        paths = []
        for target in range(len(predecessors)):
            if target == root_idx:
                paths.append([root_idx])
                continue
            path = []
            current = target
            while current != -1:
                path.append(current)
                current = predecessors[current]
            paths.append(path)
        return paths

    def compute_mst(sparse_matrix, pts, neighbor_indices, root_position, alpha=0, beta=1):
        num_points = len(pts)
        kdtree = cKDTree(pts)
        _, root_idx = kdtree.query(root_position, k=1)
        in_tree = {root_idx}
        parent = np.full(num_points, -1, dtype=int)
        dist_to_root = np.full(num_points, np.inf)
        dist_to_root[root_idx] = 0
        edge_heap = []
        if root_idx < len(neighbor_indices) and neighbor_indices[root_idx]:
            for neighbor in neighbor_indices[root_idx]:
                mst_dist = sparse_matrix[root_idx, neighbor]
                if mst_dist > 0:
                    dijkstra_dist = dist_to_root[root_idx] + mst_dist
                    total_weight = alpha * mst_dist + beta * dijkstra_dist
                    heapq.heappush(edge_heap, (total_weight, neighbor, root_idx))
        while len(in_tree) < num_points and edge_heap:
            total_weight, new_node, existing_node = heapq.heappop(edge_heap)
            if new_node in in_tree:
                continue
            mst_dist = sparse_matrix[new_node, existing_node]
            parent[new_node] = existing_node
            in_tree.add(new_node)
            dist_to_root[new_node] = dist_to_root[existing_node] + mst_dist
            if new_node < len(neighbor_indices) and neighbor_indices[new_node]:
                for neighbor in neighbor_indices[new_node]:
                    if neighbor in in_tree:
                        continue
                    mst_dist = sparse_matrix[new_node, neighbor]
                    if mst_dist > 0:
                        dijkstra_dist = dist_to_root[new_node] + mst_dist
                        total_weight = alpha * mst_dist + beta * dijkstra_dist
                        heapq.heappush(edge_heap, (total_weight, neighbor, new_node))
        return parent, root_idx

    def compute_sparse_distance_matrix(pts, droplets, k):
        num_points = len(pts)
        kdtree = cKDTree(pts)
        _, indices = kdtree.query(pts, k=min(k, num_points), workers=-1)
        if indices.ndim == 1:
            indices = indices[:, np.newaxis]
        local_delaunay_edges = set()
        for i in tqdm(range(num_points), desc="  - Building local Delaunay edges", leave=False):
            valid_indices = indices[i, 1:][indices[i, 1:] < num_points]
            if len(valid_indices) < 3:
                continue
            local_points = np.vstack([pts[i], pts[valid_indices]])
            local_map = {0: i, **{j + 1: idx for j, idx in enumerate(valid_indices)}}
            try:
                tri = Delaunay(local_points)
                for simplex in tri.simplices:
                    if 0 in simplex:
                        for idx in simplex:
                            if idx != 0:
                                local_delaunay_edges.add(tuple(sorted((i, local_map[idx]))))
            except Exception:
                continue

        global_edges_pruned = set()
        try:
            tri = Delaunay(pts)
            all_g_edges = {
                tuple(sorted((s[i], s[j])))
                for s in tri.simplices
                for i in range(4)
                for j in range(i + 1, 4)
            }
            edge_lengths = [np.linalg.norm(pts[u] - pts[v]) for u, v in all_g_edges]
            if edge_lengths:
                threshold_global = np.percentile(edge_lengths, 85)
                global_edges_pruned = {
                    e for e, length in zip(all_g_edges, edge_lengths) if length <= threshold_global
                }
        except Exception:
            pass

        final_edges = local_delaunay_edges.union(global_edges_pruned)
        rows, cols, data = [], [], []
        for u, v in final_edges:
            dist = np.linalg.norm(pts[u] - pts[v]) / 2
            mean_ldi = (droplets[u, 5] + droplets[v, 5]) / 2
            mean_pdi = (droplets[u, 6] + droplets[v, 6]) / 2
            mean_sdi = (droplets[u, 7] + droplets[v, 7]) / 2
            mean_mass = (droplets[u, 3] + droplets[v, 3]) / 2
            w_pdi = 0.1
            w_ldi = 0.1
            w_sdi = 0.1
            w_mass = 0.1
            alpha = 0.5
            feature_score = (
                (w_pdi * mean_pdi)
                + (w_sdi * mean_sdi)
                - (w_ldi * mean_ldi)
                - (w_mass * mean_mass)
            )
            weight = max(dist * np.exp(alpha * feature_score), 1e-6)
            rows.extend([u, v])
            cols.extend([v, u])
            data.extend([weight, weight])

        sparse_matrix = coo_matrix((data, (rows, cols)), shape=(num_points, num_points)).tocsr()
        neighbor_indices = [[] for _ in range(num_points)]
        for u, v in final_edges:
            neighbor_indices[u].append(v)
            neighbor_indices[v].append(u)
        return sparse_matrix, np.array(neighbor_indices, dtype=object)

    kdtree = cKDTree(point_cloud)
    dist, _ = kdtree.query(tree_root, k=1)
    if dist > 1e-6:
        point_cloud_with_root = np.vstack([point_cloud, tree_root])
        droplet_state_with_root = np.vstack(
            [
                droplet_matrix,
                np.array(
                    [
                        tree_root[0],
                        tree_root[1],
                        tree_root[2],
                        1.0,
                        parameters.base_radius,
                        1.0,
                        0.0,
                        0.0,
                    ]
                ),
            ]
        )
        added_root = True
    else:
        point_cloud_with_root = point_cloud
        droplet_state_with_root = droplet_matrix
        added_root = False

    graph_matrix, neighbor_indices = compute_sparse_distance_matrix(
        point_cloud_with_root, droplet_state_with_root, k=50
    )
    predecessors, root_idx = compute_mst(
        graph_matrix, point_cloud_with_root, neighbor_indices, tree_root
    )
    paths = extract_paths(predecessors, root_idx)
    if added_root:
        # The synthetic root was appended as the final row and is already
        # marked as considered by the growth stage, so it needs no path entry.
        paths = paths[:-1]

    path_attributes = np.zeros((len(point_cloud_with_root), 3))
    with ThreadPoolExecutor() as executor:
        valid_paths = [p for p in paths if p]
        list(
            tqdm(
                executor.map(
                    lambda path: update_path_attributes(path, path_attributes),
                    valid_paths,
                ),
                total=len(valid_paths),
                desc="Computing node attributes along paths",
            )
        )

    ldi_pdi_sdi_mass = droplet_state_with_root[:, [5, 6, 7, 3]]
    points_with_attributes = np.hstack(
        [point_cloud_with_root, path_attributes, ldi_pdi_sdi_mass]
    )
    return paths, points_with_attributes, root_idx, added_root


def select_skeleton_points(points_with_attributes, parameters, paths, root_index):
    """Select ordered skeleton candidates via spatial competition along DMST paths."""
    neighbor_tree = KDTree(points_with_attributes[:, :3])
    neighbor_indices_by_point = [None] * points_with_attributes.shape[0]
    for point_index in tqdm(
        range(points_with_attributes.shape[0]), desc="Building neighbor matrix"
    ):
        point_coordinates = points_with_attributes[point_index, :3]
        path_length = (
            points_with_attributes[point_index, 4]
            if points_with_attributes[point_index, 4] != 0
            else 1e-6
        )
        neighbor_radius = max(
            np.sqrt(points_with_attributes[point_index, 5] / path_length)
            * parameters.max_radius
            * 2,
            parameters.max_radius * 0.1 * 2,
        )
        neighbor_indices = neighbor_tree.query_ball_point(
            point_coordinates, neighbor_radius
        )
        neighbor_indices_by_point[point_index] = neighbor_indices

    skeleton_point_indices = []
    considered_points = np.zeros(points_with_attributes.shape[0], dtype=bool)
    considered_points[root_index] = True
    branches = []

    while not np.all(considered_points):
        unconsidered_indices = np.where(~considered_points)[0]
        path_locations = points_with_attributes[unconsidered_indices, 5]
        path_lengths = points_with_attributes[unconsidered_indices, 4]
        path_lengths = np.where(path_lengths == 0, 1e-6, path_lengths)
        selected_offset = np.argmin(np.sqrt(path_locations / path_lengths))
        current_point_index = unconsidered_indices[selected_offset]

        path_point_indices = paths[current_point_index]
        if not path_point_indices:
            considered_points[current_point_index] = True
        else:
            branch = [
                point_index
                for point_index in path_point_indices
                if point_index not in skeleton_point_indices
            ]
            if branch:
                branches.append(branch)
                skeleton_point_indices.extend(branch)
                for added_point_index in branch:
                    considered_points[neighbor_indices_by_point[added_point_index]] = True

    ordered_skeleton_indices = []
    branch_ids = []
    for branch_idx, branch in enumerate(branches):
        ordered_skeleton_indices.extend(branch)
        branch_ids.extend([branch_idx] * len(branch))

    unique_indices = list(dict.fromkeys(ordered_skeleton_indices))
    skeleton_points_without_branch_ids = points_with_attributes[unique_indices, :][
        :, [0, 1, 2, 4, 5, 6, 7, 8, 9]
    ]
    branch_ids = np.array(
        [
            branch_ids[ordered_skeleton_indices.index(point_index)]
            for point_index in unique_indices
        ]
    )
    skeleton_points = np.column_stack(
        (
            skeleton_points_without_branch_ids[:, :5],
            branch_ids,
            skeleton_points_without_branch_ids[:, 5:],
        )
    )

    skeleton_tree = KDTree(skeleton_points[:, :3])
    nearby_skeleton_indices = [
        skeleton_tree.query_ball_point(point, parameters.base_radius * 0.1)
        for point in skeleton_points[:, :3]
    ]
    duplicate_indices = []
    for point_index in range(len(skeleton_points)):
        if point_index in duplicate_indices:
            continue
        duplicate_indices.extend(
            list(set(nearby_skeleton_indices[point_index]) - {point_index})
        )

    duplicate_indices = sorted(set(duplicate_indices))
    skeleton_points = np.delete(skeleton_points, duplicate_indices, axis=0)
    return skeleton_points


def reconstruct_skeleton_topology(parameters, skeleton_points):
    """Connect skeleton points into a root-guided weighted tree."""
    def _ensure_connectivity(points, adj):
        components = []
        visited = set()
        for i in range(len(points)):
            if i not in visited:
                component = []
                q = deque([i])
                visited.add(i)
                while q:
                    u = q.popleft()
                    component.append(u)
                    for v_neighbor in adj.get(u, set()):
                        if v_neighbor not in visited:
                            visited.add(v_neighbor)
                            q.append(v_neighbor)
                components.append(component)
        if len(components) <= 1:
            return adj
        for i in range(len(components) - 1):
            comp1_indices = components[i]
            comp2_indices = components[i + 1]
            if not comp1_indices or not comp2_indices:
                continue
            tree_comp2 = cKDTree(points[comp2_indices])
            dists, idx_in_comp2 = tree_comp2.query(points[comp1_indices], k=1)
            min_dist_idx_in_comp1 = np.argmin(dists)
            u = comp1_indices[min_dist_idx_in_comp1]
            v = comp2_indices[idx_in_comp2[min_dist_idx_in_comp1]]
            adj[u].add(v)
            adj[v].add(u)
        return adj

    def _build_graph_knn(points, params):
        adj = {i: set() for i in range(len(points))}
        tree = cKDTree(points)
        _, indices = tree.query(
            points, k=min(params.topology_neighbor_count + 1, len(points))
        )
        if indices.ndim == 1:
            indices = indices[:, np.newaxis]
        for i in range(len(points)):
            for neighbor_idx in indices[i][1:]:
                adj[i].add(neighbor_idx)
                adj[neighbor_idx].add(i)
        return adj

    def _build_weighted_tree(points, adj, params):
        num_points = len(points)
        start_node_idx = np.argmin(points[:, 2])
        parent = np.full(num_points, -1, dtype=int)
        dist_to_root = np.full(num_points, np.inf)
        dist_to_root[start_node_idx] = 0
        in_tree = {start_node_idx}
        edge_heap = []
        for neighbor in adj.get(start_node_idx, []):
            mst_dist = np.linalg.norm(points[start_node_idx] - points[neighbor])
            dijkstra_dist = dist_to_root[start_node_idx] + mst_dist
            total_weight = (
                params.topology_alpha * mst_dist + params.topology_beta * dijkstra_dist
            )
            heapq.heappush(edge_heap, (total_weight, neighbor, start_node_idx))
        while edge_heap and len(in_tree) < num_points:
            _, new_node, existing_node = heapq.heappop(edge_heap)
            if new_node in in_tree:
                continue
            in_tree.add(new_node)
            parent[new_node] = existing_node
            mst_dist = np.linalg.norm(points[new_node] - points[existing_node])
            dist_to_root[new_node] = dist_to_root[existing_node] + mst_dist
            for neighbor in adj.get(new_node, []):
                if neighbor not in in_tree:
                    mst_dist = np.linalg.norm(points[new_node] - points[neighbor])
                    dijkstra_dist = dist_to_root[new_node] + mst_dist
                    total_weight = (
                        params.topology_alpha * mst_dist
                        + params.topology_beta * dijkstra_dist
                    )
                    heapq.heappush(edge_heap, (total_weight, neighbor, new_node))
        edges = [[p_idx, i] for i, p_idx in enumerate(parent) if p_idx != -1]
        return np.array(edges) if edges else np.empty((0, 2), dtype=int)

    if skeleton_points is None or len(skeleton_points) < 2:
        return None
    points_3d = np.asarray(skeleton_points[:, :3], dtype=np.float64)

    adj = _build_graph_knn(points_3d, parameters)
    adj = _ensure_connectivity(points_3d, adj)
    return _build_weighted_tree(points_3d, adj, parameters)


def evaporate_droplets(
    droplet_state,
    skeleton_points,
    skeleton_edges,
    parameters,
    savepath,
    tree_name,
    iteration,
):
    """Evaporate droplets outside the feature-adaptive radius around the skeleton."""
    def point_to_segment_distance(point, segment_start, segment_end):
        if np.all(segment_start == segment_end):
            return np.linalg.norm(point - segment_start)
        segment_vector = segment_end - segment_start
        point_vector = point - segment_start
        t = np.dot(point_vector, segment_vector) / np.dot(segment_vector, segment_vector)
        if t < 0.0:
            closest_point = segment_start
        elif t > 1.0:
            closest_point = segment_end
        else:
            closest_point = segment_start + t * segment_vector
        return np.linalg.norm(point - closest_point)

    if not droplet_state.size or not skeleton_points.size or not skeleton_edges.size:
        return droplet_state, None
    if droplet_state.shape[1] < 8 or skeleton_points.shape[1] < 10:
        return droplet_state, None

    num_skeleton_points = skeleton_points.shape[0]
    num_skeleton_edges = skeleton_edges.shape[0]
    droplet_tree = cKDTree(droplet_state[:, :3])
    base_radius = parameters.base_radius
    min_neighbors = parameters.min_neighbors
    neighbor_counts = np.array(
        [
            len(droplet_tree.query_ball_point(point, base_radius))
            for point in droplet_state[:, :3]
        ]
    )
    density_mask = neighbor_counts >= min_neighbors
    droplet_state = droplet_state[density_mask]
    num_droplets = droplet_state.shape[0]
    if num_droplets == 0:
        return droplet_state, None

    skeleton_tree = cKDTree(skeleton_points[:, :3])
    adjacency = {i: [] for i in range(num_skeleton_points)}
    for u, v in skeleton_edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    distances = np.full(num_droplets, np.inf)
    nearest_edge_indices = np.full(num_droplets, -1, dtype=int)
    k_search = parameters.topology_neighbor_count
    _, nearest_skeleton_point_indices = skeleton_tree.query(
        droplet_state[:, :3], k=min(k_search, num_skeleton_points)
    )
    if nearest_skeleton_point_indices.ndim == 1:
        nearest_skeleton_point_indices = nearest_skeleton_point_indices[:, np.newaxis]
    edge_map = {tuple(sorted(edge)): i for i, edge in enumerate(skeleton_edges)}

    for droplet_index in range(num_droplets):
        droplet_point = droplet_state[droplet_index, :3]
        minimum_distance_for_point = np.inf
        best_edge_index = -1
        candidate_edges = set()
        for skeleton_point_index in nearest_skeleton_point_indices[droplet_index]:
            for neighbor_idx in adjacency[skeleton_point_index]:
                edge_tuple = tuple(sorted((skeleton_point_index, neighbor_idx)))
                candidate_edges.add(edge_tuple)
        if not candidate_edges:
            continue
        for u, v in candidate_edges:
            dist = point_to_segment_distance(
                droplet_point, skeleton_points[u, :3], skeleton_points[v, :3]
            )
            if dist < minimum_distance_for_point:
                minimum_distance_for_point = dist
                best_edge_index = edge_map[tuple(sorted((u, v)))]
        distances[droplet_index] = minimum_distance_for_point
        nearest_edge_indices[droplet_index] = best_edge_index

    valid_mask = nearest_edge_indices != -1
    droplet_state = droplet_state[valid_mask]
    distances = distances[valid_mask]
    nearest_edge_indices = nearest_edge_indices[valid_mask]

    edge_radii = np.zeros(num_skeleton_edges)
    edge_radii_std = np.zeros(num_skeleton_edges)
    edge_to_distances = [[] for _ in range(num_skeleton_edges)]
    for droplet_index, edge_index in enumerate(nearest_edge_indices):
        edge_to_distances[edge_index].append(distances[droplet_index])
    for edge_index in range(num_skeleton_edges):
        dists = edge_to_distances[edge_index]
        if dists:
            edge_radii[edge_index] = np.mean(dists)
            edge_radii_std[edge_index] = np.std(dists)

    skeleton_ldi = skeleton_points[:, 6]
    skeleton_pdi = skeleton_points[:, 7]
    skeleton_sdi = skeleton_points[:, 8]
    skeleton_mass = skeleton_points[:, 9]
    edge_endpoints = skeleton_edges[nearest_edge_indices]
    ref_mass = (skeleton_mass[edge_endpoints[:, 0]] + skeleton_mass[edge_endpoints[:, 1]]) / 2
    ref_ldi = (skeleton_ldi[edge_endpoints[:, 0]] + skeleton_ldi[edge_endpoints[:, 1]]) / 2
    ref_pdi = (skeleton_pdi[edge_endpoints[:, 0]] + skeleton_pdi[edge_endpoints[:, 1]]) / 2
    ref_sdi = (skeleton_sdi[edge_endpoints[:, 0]] + skeleton_sdi[edge_endpoints[:, 1]]) / 2

    droplet_mass = droplet_state[:, 3]
    droplet_ldi = droplet_state[:, 5]
    droplet_pdi = droplet_state[:, 6]
    droplet_sdi = droplet_state[:, 7]

    def norm(x):
        min_val, max_val = np.min(x), np.max(x)
        return (x - min_val) / (max_val - min_val + 1e-6)

    mass_norm = norm(ref_mass)
    ldi_norm = norm(ref_ldi)
    pdi_norm = norm(ref_pdi)
    sdi_norm = norm(ref_sdi)
    droplet_mass_norm = norm(droplet_mass)
    droplet_ldi_norm = norm(droplet_ldi)
    droplet_pdi_norm = norm(droplet_pdi)
    droplet_sdi_norm = norm(droplet_sdi)

    factor = (
        1.0
        + parameters.w_mass * (mass_norm + droplet_mass_norm)
        + parameters.w_ldi * (ldi_norm + droplet_ldi_norm)
        + parameters.w_pdi * (pdi_norm + droplet_pdi_norm)
        + parameters.w_sdi * (sdi_norm + droplet_sdi_norm)
    )
    base_thresh = edge_radii[nearest_edge_indices] + edge_radii_std[nearest_edge_indices]
    thresh = base_thresh * factor
    retained_droplets = droplet_state[distances <= thresh]

    if parameters.save_intermediate_results:
        output_dir = os.path.join(savepath, tree_name)
        os.makedirs(output_dir, exist_ok=True)
        pcd_before = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(droplet_state[:, :3])
        )
        o3d.io.write_point_cloud(
            os.path.join(output_dir, f"{tree_name}_iter_{iteration}_before_evaporation.ply"),
            pcd_before,
        )
        pcd_after = o3d.geometry.PointCloud(
            o3d.utility.Vector3dVector(retained_droplets[:, :3])
        )
        o3d.io.write_point_cloud(
            os.path.join(output_dir, f"{tree_name}_iter_{iteration}_after_evaporation.ply"),
            pcd_after,
        )
        evap_filename = os.path.join(
            output_dir, f"{tree_name}_iter_{iteration}_droplets.txt"
        )
        np.savetxt(
            evap_filename,
            retained_droplets,
            fmt="%.6f",
            header="X Y Z mass radius LDI PDI SDI",
            delimiter=" ",
            comments="",
        )
    return retained_droplets, edge_radii


def compute_entropy_metric(
    ldi,
    pdi,
    sdi,
    alpha,
    beta,
    gamma_sdi: float = 0.3,
    C_constant: float = 1.0,
    clip_eps: float = 1e-6,
    subsample_size: int | None = 7500,
) -> float:
    """Compute the KDE-transformed skeleton entropy metric for droplet convergence."""
    if not isinstance(C_constant, (int, float)) or C_constant <= 0:
        raise ValueError("C_constant must be a positive number.")

    ldi_arr = np.clip(np.asarray(ldi), clip_eps, 1.0 - clip_eps)
    pdi_arr = np.clip(np.asarray(pdi), clip_eps, 1.0 - clip_eps)
    sdi_arr = np.clip(np.asarray(sdi), clip_eps, 1.0 - clip_eps)
    num_points = len(ldi_arr)

    if num_points == 0:
        return 1.0

    if subsample_size is not None and num_points > subsample_size:
        indices = np.random.choice(num_points, subsample_size, replace=False)
        ldi_sample = ldi_arr[indices]
        pdi_sample = pdi_arr[indices]
        sdi_sample = sdi_arr[indices]
    else:
        ldi_sample = ldi_arr
        pdi_sample = pdi_arr
        sdi_sample = sdi_arr

    def _calculate_kde_densities(data_sample):
        n_pts = len(data_sample)
        if n_pts == 0:
            return None, "Empty data sample"
        data_skl = data_sample[:, np.newaxis]
        std_dev = np.std(data_sample)
        if n_pts > 1 and std_dev > 1e-9:
            bandwidth = max(1.06 * std_dev * (n_pts ** (-0.2)), 1e-7)
        else:
            bandwidth = 0.1 if n_pts == 1 else 1e-5
        try:
            kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
            kde.fit(data_skl)
            return np.exp(kde.score_samples(data_skl)), None
        except Exception as exc:
            return None, f"KDE computation failed: {exc}"

    p_ldi_values, _ = _calculate_kde_densities(ldi_sample)
    p_pdi_values, _ = _calculate_kde_densities(pdi_sample)
    p_sdi_values, _ = _calculate_kde_densities(sdi_sample)

    if p_ldi_values is None or p_pdi_values is None or p_sdi_values is None:
        return 1.0

    p_ldi_values = np.clip(p_ldi_values, clip_eps, np.inf)
    p_pdi_values = np.clip(p_pdi_values, clip_eps, np.inf)
    p_sdi_values = np.clip(p_sdi_values, clip_eps, np.inf)
    s_terms_ldi = alpha * p_ldi_values * np.log(p_ldi_values)
    s_terms_pdi = beta * p_pdi_values * np.log(p_pdi_values)
    s_terms_sdi = gamma_sdi * p_sdi_values * np.log(p_sdi_values)
    s_avg = np.mean(s_terms_ldi + s_terms_pdi + s_terms_sdi)
    denominator = C_constant + s_avg

    if denominator <= 1e-9:
        return 1.0

    return float(C_constant / denominator)


def has_converged(
    prev_entropy,
    curr_entropy,
    iteration: int,
    delta: float,
    max_iterations: int,
    tree_grow_thresh: int,
) -> bool:
    """Return whether the entropy trajectory satisfies the stopping criterion."""
    if iteration <= tree_grow_thresh:
        return False
    if iteration >= max_iterations:
        return True
    if prev_entropy is not None and prev_entropy != 0:
        relative_change = abs(curr_entropy - prev_entropy) / abs(prev_entropy)
        if relative_change < delta:
            return True
    return False


def save_entropy_plot(entropy_history, iterations, savepath, name) -> None:
    """Save an entropy-versus-iteration diagnostic plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    available_fonts = {font.name for font in fm.fontManager.ttflist}
    chosen_family = (
        "Times New Roman"
        if "Times New Roman" in available_fonts
        else "DejaVu Serif"
        if "DejaVu Serif" in available_fonts
        else "serif"
    )
    serif_font = fm.FontProperties(family=chosen_family)
    plt.figure(figsize=(8, 6))
    plt.plot(
        iterations,
        entropy_history,
        marker="o",
        linestyle="-",
        color="#1f77b4",
        linewidth=2,
        markersize=8,
    )
    plt.xlabel("Iteration", fontsize=14, fontproperties=serif_font)
    plt.ylabel("Entropy", fontsize=14, fontproperties=serif_font)
    plt.title("Entropy Change Over Iterations", fontsize=16, fontproperties=serif_font)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xticks(fontsize=12, fontproperties=serif_font)
    plt.yticks(fontsize=12, fontproperties=serif_font)
    plot_filename = os.path.join(savepath, name, f"entropy_history_{name}.png")
    os.makedirs(os.path.dirname(plot_filename), exist_ok=True)
    plt.savefig(plot_filename, dpi=300, bbox_inches="tight")
    plt.close()
