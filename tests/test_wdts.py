"""Unit and synthetic integration tests for the modular WDTS package."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wdts.cli import build_parser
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
    compute_entropy_metric,
    has_converged,
    reconstruct_skeleton_topology as stage1_reconstruct_topology,
    save_entropy_plot,
)
from wdts.interwoven_optimization import (
    InterwovenOptimizationConfig,
    enforce_minimum_edge_length,
    estimate_trunk_base_radius,
    initialize_edge_references,
    project_edges_onto_constraints,
    reconstruct_skeleton_topology as stage2_reconstruct_topology,
    run_interwoven_optimization,
    smooth_skeleton_globally,
)
from wdts.io import load_point_cloud, load_skeleton, save_skeleton
from wdts.skeletonization import SkeletonizationConfig


def _make_synthetic_y_tree() -> tuple[np.ndarray, np.ndarray]:
    """Build a small Y-shaped cylinder TLS point cloud and initial centerline."""
    rng = np.random.default_rng(42)
    points = []
    # Trunk along Z from 0 to 2.0 m, radius 0.10 m
    for z in np.linspace(0.0, 2.0, 25):
        angles = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
        for ang in angles:
            points.append([0.10 * np.cos(ang), 0.10 * np.sin(ang), z])
    # Two branches from (0, 0, 2.0) to (+/-0.8, 0, 3.0)
    for sign in (-1.0, 1.0):
        for t in np.linspace(0.1, 1.0, 12):
            cx, cz = sign * 0.8 * t, 2.0 + 1.0 * t
            for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
                points.append([cx + 0.05 * np.cos(ang), 0.05 * np.sin(ang), cz])
    cloud = np.asarray(points, dtype=np.float64) + rng.normal(0.0, 0.002, size=(len(points), 3))

    skeleton = np.array(
        [
            [0.01, -0.01, 0.0],
            [0.02, 0.01, 0.5],
            [-0.01, 0.01, 1.0],
            [0.01, -0.01, 1.5],
            [0.0, 0.0, 2.0],
            [-0.4, 0.01, 2.5],
            [-0.8, 0.0, 3.0],
            [0.4, -0.01, 2.5],
            [0.8, 0.0, 3.0],
        ],
        dtype=np.float64,
    )
    return cloud, skeleton


class TestWDTS(unittest.TestCase):
    def test_cli_parses_all_subcommands(self):
        parser = build_parser()
        args_pipe = parser.parse_args(["pipeline", "tree.txt", "-o", "out", "--gamma", "0.15"])
        self.assertEqual(args_pipe.command, "pipeline")
        self.assertAlmostEqual(args_pipe.gamma, 0.15)
        self.assertEqual(args_pipe.major_iterations, 2)

        args_ske = parser.parse_args(["skeletonize", "tree.txt", "--skeleton-iterations", "4"])
        self.assertEqual(args_ske.command, "skeletonize")
        self.assertEqual(args_ske.skeleton_iterations, 4)

        args_opt = parser.parse_args(
            ["optimize", "--tls", "tree.txt", "--skeleton", "init.ply", "-o", "opt.ply", "--jobs", "2"]
        )
        self.assertEqual(args_opt.command, "optimize")
        self.assertEqual(args_opt.jobs, 2)

    def test_io_roundtrip_txt_and_ply(self):
        cloud, skeleton = _make_synthetic_y_tree()
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [4, 7], [7, 8]])
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "cloud.txt"
            np.savetxt(txt_path, cloud, header="x y z", comments="")
            loaded_cloud = load_point_cloud(txt_path)
            np.testing.assert_allclose(loaded_cloud, cloud, atol=1e-5)

            ply_path = Path(tmp) / "skeleton.ply"
            save_skeleton(ply_path, skeleton, edges)
            loaded_ske = load_skeleton(ply_path)
            np.testing.assert_allclose(loaded_ske, skeleton, atol=1e-5)

    def test_shape_descriptors_linear_vs_spherical(self):
        line = np.column_stack([np.linspace(0, 1, 20), np.zeros(20), np.zeros(20)])
        ldi, pdi, sdi = compute_shape_descriptors(line)
        self.assertGreater(ldi, 0.95)
        self.assertLess(pdi + sdi, 0.05)

        rng = np.random.default_rng(7)
        sphere = rng.normal(size=(200, 3))
        ldi_s, _, sdi_s = compute_shape_descriptors(sphere)
        self.assertGreater(sdi_s, 0.4)
        self.assertLess(ldi_s, 0.5)

    def test_base_geometry_and_droplet_primitives(self):
        cloud, _ = _make_synthetic_y_tree()
        radius, max_radius, root = estimate_tree_base_geometry(cloud)
        self.assertIsNotNone(root)
        self.assertAlmostEqual(radius, 0.10, delta=0.02)
        self.assertGreaterEqual(max_radius, radius)

        unchanged = downsample_if_needed(cloud, base_radius=radius, threshold=10000)
        self.assertEqual(len(unchanged), len(cloud))

        cfg = SkeletonizationConfig(tree_root=root, base_radius=radius, max_radius=max_radius)
        masses, radii, ldi, pdi, sdi = initialize_droplets(cloud[:60], cfg)
        state = np.column_stack((cloud[:60], masses, radii, ldi, pdi, sdi))
        state = update_droplet_masses(state, cfg)
        self.assertEqual(state.shape, (60, 8))

        obj, fallback = create_contraction_objective(state[:10, :3], state[:10, 3], gamma=0.1)
        self.assertTrue(np.isfinite(obj(fallback)))

        # Duplicate first droplet to verify mass-conserving merge
        dup = np.vstack([state[:5], state[0:1]])
        merged = merge_droplets(dup, k=0.01)
        self.assertEqual(len(merged), 5)
        self.assertAlmostEqual(np.sum(merged[:, 3]), np.sum(dup[:, 3]), places=6)

    def test_entropy_convergence_and_plot(self):
        ldi = np.full(50, 0.85)
        pdi = np.full(50, 0.10)
        sdi = np.full(50, 0.05)
        metric = compute_entropy_metric(ldi, pdi, sdi, alpha=0.99, beta=0.01)
        self.assertTrue(np.isfinite(metric))
        self.assertFalse(has_converged(0.5, 0.5, iteration=2, delta=1e-4, max_iterations=5, tree_grow_thresh=3))
        self.assertTrue(has_converged(0.5, 0.5, iteration=4, delta=1e-4, max_iterations=5, tree_grow_thresh=3))
        with tempfile.TemporaryDirectory() as tmp:
            save_entropy_plot([0.9, 0.7, 0.65], [1, 2, 3], tmp, "sample")
            self.assertTrue((Path(tmp) / "sample" / "entropy_history_sample.png").is_file())

    def test_topology_and_interwoven_optimization_synthetic(self):
        cloud, skeleton = _make_synthetic_y_tree()
        s_cfg = SkeletonizationConfig()
        s_cfg.topology_neighbor_count = 4
        edges1 = stage1_reconstruct_topology(s_cfg, skeleton)
        self.assertEqual(len(edges1), len(skeleton) - 1)

        o_cfg = InterwovenOptimizationConfig(
            max_major_iterations=1,
            refinement_iterations=2,
            n_jobs=1,
            topology_k=4,
        )
        edges2 = stage2_reconstruct_topology(o_cfg, skeleton)
        self.assertEqual(len(edges2), len(skeleton) - 1)
        self.assertAlmostEqual(estimate_trunk_base_radius(skeleton, cloud), 0.10, delta=0.02)

        initialize_edge_references(o_cfg, skeleton, edges2)
        smoothed = smooth_skeleton_globally(skeleton, edges2, o_cfg)
        projected = project_edges_onto_constraints(smoothed, edges2, o_cfg, current_angle_limit_deg=15.0)
        enforced = enforce_minimum_edge_length(projected, edges2, o_cfg)
        self.assertEqual(enforced.shape, skeleton.shape)
        self.assertTrue(np.all(np.isfinite(enforced)))

        with tempfile.TemporaryDirectory() as tmp:
            tls_path = Path(tmp) / "tree.txt"
            init_path = Path(tmp) / "init.ply"
            out_path = Path(tmp) / "optimized.ply"
            np.savetxt(tls_path, cloud)
            save_skeleton(init_path, skeleton, edges2)
            res = run_interwoven_optimization(tls_path, init_path, out_path, config=o_cfg)
            self.assertTrue(res.output_path.is_file())
            self.assertEqual(len(res.points), len(skeleton))
            self.assertEqual(len(res.edges), len(skeleton) - 1)


if __name__ == "__main__":
    unittest.main()
