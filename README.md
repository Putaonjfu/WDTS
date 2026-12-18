# WDTS

**Water Droplet Model-Driven Entropy Optimization for Individual Tree Skeletonization from Terrestrial Laser Scanning Point Clouds**

[![ISPRS JPRS 2026](https://img.shields.io/badge/ISPRS%20JPRS%202026-10.1016%2Fj.isprsjprs.2026.04.050-0F766E)](https://doi.org/10.1016/j.isprsjprs.2026.04.050)
[![Tests](https://github.com/Putaonjfu/WDTS/actions/workflows/tests.yml/badge.svg)](https://github.com/Putaonjfu/WDTS/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official Python implementation of **WDTS**, published in *ISPRS Journal of Photogrammetry and Remote Sensing*, Vol. 238, pp. 81–113 (2026).

---

## Overview

**WDTS** extracts a compact, well-centered, and topologically coherent 3D skeleton from an individual-tree Terrestrial Laser Scanning (TLS) point cloud. Modeled after physical water-droplet dynamics and driven by skeleton entropy reduction, WDTS handles occlusion, noise, and heterogeneous branch densities through a two-stage framework:

![WDTS pipeline](pipeline.png)

### Method Stages & Code Mapping

| Stage | Paper Panel | Method Summary | Implementation |
| :--- | :---: | :--- | :--- |
| **1. Initial Water Droplets** | `(a)` | Estimate trunk base geometry (lowest 0.2 m slice), voxel-downsample dense clouds, and initialize droplet mass, adaptive search radius, and local PCA shape descriptors (`LDI`, `PDI`, `SDI`). | [`wdts/droplet_model.py`](wdts/droplet_model.py) |
| **2. Contraction & Merging** | `(b)`–`(c)` | Minimize a mass-weighted Huber + radial-variance contraction objective (`L-BFGS-B`, weighted by `gamma`), update droplet masses from local density & linearity, and fuse overlapping droplets while conserving mass. | [`wdts/droplet_model.py`](wdts/droplet_model.py) |
| **3. Growth, Evaporation & Entropy Reduction** | `(d)`–`(e)` | Build a feature-weighted hybrid local/global Delaunay graph, perform DMST-guided growth and spatial competition to extract candidate branches, evaporate redundant droplets outside adaptive edge radii, and monitor KDE-transformed skeleton entropy until convergence. | [`wdts/entropy_growth.py`](wdts/entropy_growth.py), [`wdts/skeletonization.py`](wdts/skeletonization.py) |
| **4. Geometric-Topological Interwoven Optimization** | `(f)` | Alternate constrained per-edge SLSQP centeredness refinement (bounding-sphere, length-preservation, and decaying rotation limits `20° → 5°`), two-hop Laplacian smoothing, constraint projection, minimum edge-length enforcement, and hybrid Delaunay/DMST topology reconstruction. | [`wdts/interwoven_optimization.py`](wdts/interwoven_optimization.py) |

### Enhancements Over the Published Paper (Stage 2 Interwoven Optimization)

> **Note:** While Stage 1 faithfully follows the published ISPRS JPRS (2026) formulation, the released Stage 2 implementation ([`wdts/interwoven_optimization.py`](wdts/interwoven_optimization.py)) incorporates several **post-publication algorithmic and stability enhancements** on top of Section 3.5 (Eqs. 15–16 and Table 2) to further improve branch smoothness, prevent drift/shrinkage, and accelerate convergence.

| Aspect | Published Paper (Sec. 3.5 & Table 2) | Released Codebase (`wdts/interwoven_optimization.py`) |
| :--- | :--- | :--- |
| **Global Multi-Hop Smoothing** | Not included (only progressive endpoint updates via Eq. 16). | **Added `smooth_skeleton_globally`**: applies **1-hop Laplacian smoothing** (`laplacian_lambda = 0.05`) followed by **2-hop neighborhood smoothing** (`twohop_lambda = 0.05`) after each inner geometry step to suppress local jitter and improve branch continuity. |
| **Post-Smoothing Constraint Projection & Anti-Shrinkage** | Constraints enforced only inside the per-edge SLSQP solver (Eq. 15). | **Added `project_edges_onto_constraints` & `enforce_minimum_edge_length`**: re-projects smoothed edges toward reference direction (`angle_projection_weight = 0.6`) and length (`length_projection_weight = 0.8`), and prevents edge collapse below `90%` of reference length (`min_edge_length_factor = 0.9`). |
| **Decaying Rotation Bound & Fixed Reference Anchors** | Fixed rotation threshold $\theta_{\max} = 10^\circ$. | **Linearly decays** `max_rotation_angle` from `20°` to `5°` across inner steps while anchoring against fixed initial edge references (`use_fixed_reference_for_rotation`, `use_fixed_reference_for_length`) to allow coarse centering early and prevent cumulative drift later. |
| **Adaptive Association & Per-Edge Outlier Filtering** | Nearest-edge assignment with global long-edge pruning. | Automatically estimates trunk base radius (`estimate_trunk_base_radius`, bottom `0.2 m` slice) to bound TLS-to-edge matching (`association_radius_factor = 2.0`), applies **per-edge residual filtering** (`mean + 1.0 * std`), and aggregates shared vertex updates weighted by edge support counts. |

All added steps (smoothing, post-projection, minimum edge length, noise filtering, and fixed references) are configurable via `InterwovenOptimizationConfig` (e.g., setting `enable_global_smoothing=False`, `enable_post_projection=False`, `enable_min_edge_length=False`) for ablation studies or closer comparison with the paper baseline.

---

## Installation

Python **3.10** is recommended.

```bash
git clone https://github.com/Putaonjfu/WDTS.git
cd WDTS

conda create -n wdts python=3.10 -y
conda activate wdts
pip install -r requirements.txt

# Optional: install as an editable package to enable the `wdts` CLI command
pip install -e . --no-deps
```

---

## Quick Start

### End-to-End Two-Stage Pipeline

Run both Stage 1 (water-droplet skeletonization) and Stage 2 (interwoven optimization) on the bundled TLS sample (`example_data/Tree_1.txt`, 84,556 points):

```bash
python run_wdts.py pipeline example_data/Tree_1.txt --output results
# Or, if installed via `pip install -e .`:
wdts pipeline example_data/Tree_1.txt --output results
```

> **Runtime note:** Full two-stage processing of `Tree_1.txt` (84,556 points) can take tens of minutes on a CPU depending on core count. Use `--jobs` to control parallel threads during Stage 2 edge fitting (defaults to `-1`, using all CPU cores).

Main outputs written to `results/<tree_id>/`:

```text
results/Tree_1/
├── initial_skeleton.ply          # Stage 1 entropy-reduced skeleton (ASCII PLY LineSet)
├── initial_skeleton_points.txt   # Stage 1 vertices with path, branch_id, LDI/PDI/SDI & mass
└── optimized_skeleton.ply        # Stage 2 final skeleton after interwoven optimization
```

### Run Individual Stages

**Stage 1 only — Water-droplet skeletonization:**

```bash
python run_wdts.py skeletonize example_data/Tree_1.txt --output results --gamma 0.1
```

**Stage 2 only — Geometric-topological interwoven optimization:**

```bash
python run_wdts.py optimize \
  --tls example_data/Tree_1.txt \
  --skeleton example_data/Tree_1_ske_without_interwoven_op.ply \
  --output results/Tree_1/optimized_skeleton.ply
```

### Python API

```python
from wdts import (
    InterwovenOptimizationConfig,
    SkeletonizationConfig,
    run_pipeline,
)

result = run_pipeline(
    input_path="example_data/Tree_1.txt",
    output_dir="results",
    gamma=0.1,
    skeletonization_config=SkeletonizationConfig(),
    interwoven_config=InterwovenOptimizationConfig(max_major_iterations=2),
)
print("Initial skeleton:", result.initial_skeleton_path)
print("Optimized skeleton:", result.optimized_skeleton_path)
```

---

## CLI Options

Run `python run_wdts.py --help` (or `<subcommand> --help`) to inspect all options.

| Option | Commands | Default | Description |
| :--- | :--- | :--- | :--- |
| `input` | `pipeline`, `skeletonize` | Required | Input TLS point cloud (`.txt`, `.csv`, `.xyz`, `.ply`, or `.pcd`) |
| `-o`, `--output` | All | `results` | Output root directory (`pipeline`/`skeletonize`) or `.ply` file path (`optimize`) |
| `--tree-id` | `pipeline`, `skeletonize` | Input stem | Output subdirectory name |
| `--gamma` | `pipeline`, `skeletonize` | `0.1` | Contraction trade-off weight between Huber and radial variance terms |
| `--skeleton-iterations` | `pipeline`, `skeletonize` | `5` | Maximum water-droplet entropy-reduction iterations |
| `--major-iterations` | `pipeline`, `optimize` | `2` | Maximum geometric-topological interwoven major iterations |
| `--refinement-iterations` | `pipeline`, `optimize` | `10` | Inner geometry refinement iterations per major iteration |
| `--jobs` | `pipeline`, `optimize` | `-1` | Number of parallel worker threads for edge optimization (`-1` = all cores) |
| `--save-intermediate` | All | `False` | Retain per-iteration droplet states, intermediate `.ply` skeletons, and entropy curves |

---

## Repository Structure

```text
WDTS/
├── wdts/                                # Modular Python package aligned with the paper
│   ├── __init__.py                      # Public API exports
│   ├── io.py                            # Unified point-cloud & PLY LineSet I/O
│   ├── droplet_model.py                 # Stage 1 (a-c): base fitting, PCA descriptors, contraction & merging
│   ├── entropy_growth.py                # Stage 1 (d-e): hybrid Delaunay, DMST growth, evaporation & entropy
│   ├── skeletonization.py               # Stage 1 orchestrator & SkeletonizationConfig
│   ├── interwoven_optimization.py       # Stage 2 (f): SLSQP edge fitting, smoothing, projection & DMST topology
│   ├── pipeline.py                      # End-to-end two-stage pipeline
│   └── cli.py                           # Command-line interface
├── example_data/
│   ├── Tree_1.txt                       # Sample TLS point cloud (84,556 points)
│   ├── Tree_1_ske_without_interwoven_op.ply  # Reference Stage 1 skeleton
│   └── Tree_1_ske_within_interwoven_op.ply   # Reference Stage 2 optimized skeleton
├── tests/                               # Unit & regression tests (pytest)
├── run_wdts.py                          # Repository-level CLI launcher
├── pyproject.toml                       # Package & CLI entry-point configuration
├── requirements.txt                     # Pinned dependencies
├── CITATION.cff                         # GitHub citation metadata
├── LICENSE                              # MIT License
└── pipeline.png                         # Paper methodology overview figure
```

---

## Testing

```bash
pip install pytest
pytest -q
```

---

## Citation

If you find WDTS useful in your research, please cite our paper:

```bibtex
@article{pu2026wdts,
  title={WDTS: Water droplet model-driven entropy optimization for individual tree skeletonization from terrestrial laser scanning point clouds},
  author={Pu, Tao and Du, Shenglan and Sui, Mingming and Chen, Dong and Shen, Yueqian and Chen, Yanming and Kong, Yiyang and Wang, Ziyou and Poovvancheri, Jiju and Zhang, Liqiang},
  journal={ISPRS Journal of Photogrammetry and Remote Sensing},
  volume={238},
  pages={81--113},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.isprsjprs.2026.04.050}
}
```

## License

This project is released under the [MIT License](LICENSE).
