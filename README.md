# Flow-Warp: Explicit Optical-Flow Temporal Regularization for EHT Dynamic Black-Hole Imaging

This repository contains the core algorithm and reproducible experiments behind the manuscript

> **"Explicit Optical-Flow Temporal Regularization for Event Horizon Telescope Dynamic Black-Hole Imaging"** (Planet-2026-0014).

**Flow-Warp** couples a differentiable `grid_sample` backward warp with a maximum-likelihood RML loop to reconstruct, simultaneously, a time series of black-hole images *and* an explicit per-frame displacement (flow) field. It does not modify the VLBI forward model and requires no trained network. The flow can be a free per-pixel field or a low-dimensional *analytic* motion (rigid rotation, translation, affine), which acts as a strong, interpretable temporal prior.

## Key components

- `src/flow/warp.py` — the explicit `torch.grid_sample` backward warp (finite displacement, no linearization).
- `src/flow/joint_opt.py` — the joint $\chi^2$ + Flow-Warp alternating optimization (I-step L-BFGS-B with the `ehtim` forward model; w-step coarse-to-fine + analytic flow).
- `src/flow/alt_opt.py` — the "anchor" post-processing variant.
- `src/patch_ehtim.py` — fix for an `ehtim` 1.3.2 `Obsdata.tlist` bug that silently breaks closure quantities on equal-length time groups.
- `src/baseline/` — static RML, $R_{\rm dt}$ (movie RML), and self-calibration baselines.
- `src/sim/` — synthetic truth generation (rotating crescent, translating hotspot) and VLBI forward simulation through real $(u,v)$ coverage.
- `src/metrics/metrics.py` — RMSE, SSIM, emission-mask flow diagnostics.

## Installation

The pipeline runs inside WSL2 with a `conda-forge` environment. The reference environment is:

```bash
conda create -n eht -c conda-forge python=3.10 pynfft numpy=1.26.4 scipy astropy matplotlib -y
conda activate eht
pip install ehtim==1.3.2
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Import order matters:** import `ehtim` *before* `torch`, and disable the astropy IERS network download (`iers.conf.auto_download = False`) before saving/loading uvfits. See the module docstrings.

## Reproducing the results in the manuscript

The four reviewer-requested quantitative experiments are standalone scripts:

| Experiment | Script | Manuscript |
|---|---|---|
| Detection-sensitivity calibration (injection into the six-snapshot M87\* coverage) | `experiments/detection_sensitivity.py` | §5.8, Table 6 |
| Finite vs. linearized warp with small-displacement control | `experiments/linearized_comparison.py` | §5.2, Table 2b |
| Moving feature on stationary emission (relative motion) | `experiments/relative_motion.py` | §5.10 |
| Reproduction of the four `ehtim` $R_{\rm flow}$ source bugs | `experiments/repro_ehtim_flow_bugs.py` | §4.2 |
| Sgr A\* dynamic imaging | `experiments/run_sgra.py` | §5.9 |

Run them from the repository root, e.g.:

```bash
python experiments/linearized_comparison.py
python experiments/repro_ehtim_flow_bugs.py
python experiments/detection_sensitivity.py \
    --manifest data/processed/manifest.json --snapdir data/processed \
    --asym 0.1 0.3 0.5 0.7 --dtheta 0 10 30
```

## Data

The observational data are public EHT releases and are **not** bundled here:

- M87\* 2017 SR1: DOI [10.25739/g85n-f134](https://doi.org/10.25739/g85n-f134) (`SR1_M87_2017_095_hi_hops_netcal_StokesI.uvfits`).
- Sgr A\* 2017: DOI [10.25739/m140-ct59](https://doi.org/10.25739/m140-ct59) (`ER6_SGRA_2017_{096,097}_hi_hops_netcal-LMTcal_StokesI.uvfits`).

Place the uvfits files under `data/raw/` and run `src/data/split.py` and `src/baseline/static_rml_selfcal.py` as described in their docstrings.

## License

MIT. See [LICENSE](LICENSE).
