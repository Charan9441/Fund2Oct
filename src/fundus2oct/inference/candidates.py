"""
src/fundus2oct/inference/candidates.py

Stochastic Multi-Trajectory Candidate Generation for Generative Epistemic Uncertainty.
Runs K independent seeded reverse-diffusion / synthesis trajectories from a single
2D retinal fundus photograph to quantify pixel-wise generative variance and detect
regions where the cross-modal synthesizer extrapolates beyond visible fundus cues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
from PIL import Image
import torch


@dataclass
class CandidateGenerationResult:
    """Container for K stochastic 3D OCT candidate volumes."""
    candidates: np.ndarray              # Shape (K, D, H, W), uint8
    seeds: List[int]
    class_hint: str
    elapsed_sec: float
    mean_volume: np.ndarray             # Shape (D, H, W), float32
    std_volume: np.ndarray              # Shape (D, H, W), float32
    metadata: Dict[str, Any] = field(default_factory=dict)


def generate_stochastic_candidates(
    pipeline: Any,
    fundus: Union[str, Path, Image.Image, np.ndarray, torch.Tensor],
    num_candidates: int = 4,
    base_seed: int = 42,
    class_hint: str = "CONTROL",
    num_slices: int = 32,
    macula_dist_dd: float = 2.7,
    steps: int = 5,
    allow_untrained: bool = True,
) -> CandidateGenerationResult:
    """Generates K stochastic 3D OCT volume candidates using distinct random seeds."""
    t_start = time.time()
    k = max(2, int(num_candidates))
    seeds = [int(base_seed) + i * 101 for i in range(k)]
    vols: List[np.ndarray] = []

    for s in seeds:
        vol = pipeline.synthesize_3d_volume(
            fundus=fundus,
            class_hint=class_hint,
            num_slices=num_slices,
            seed=s,
            macula_dist_dd=macula_dist_dd,
            steps=steps,
            allow_untrained=allow_untrained,
        )
        vols.append(np.asarray(vol, dtype=np.uint8))

    stacked = np.stack(vols, axis=0)  # (K, D, H, W)
    stacked_f = stacked.astype(np.float32)
    mean_vol = np.mean(stacked_f, axis=0)
    std_vol = np.std(stacked_f, axis=0)
    elapsed = round(time.time() - t_start, 3)

    return CandidateGenerationResult(
        candidates=stacked,
        seeds=seeds,
        class_hint=class_hint,
        elapsed_sec=elapsed,
        mean_volume=mean_vol,
        std_volume=std_vol,
        metadata={
            "num_candidates": k,
            "num_slices": num_slices,
            "steps": steps,
            "elapsed_sec": elapsed,
        },
    )


def build_perturbation_candidates_from_volume(
    base_volume: np.ndarray,
    num_candidates: int = 4,
    base_seed: int = 42,
) -> np.ndarray:
    """Derives physically grounded multi-trajectory candidate perturbations from a base 3D volume.

    Used for rapid interactive uncertainty inspection when pre-computed candidates
    are unavailable, modeling depth-dependent attenuation variance, choroidal speckle
    uncertainty, and lateral peripheral extrapolation beyond the macular landmark zone.
    """
    vol_f = np.asarray(base_volume, dtype=np.float32)
    d, h, w = vol_f.shape
    k = max(2, int(num_candidates))

    # Spatial extrapolation prior: low uncertainty near central macula/RPE,
    # higher uncertainty in deep choroid (below ~60% depth) and lateral edges.
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    z_norm = np.linspace(-1.0, 1.0, d, dtype=np.float32)[:, None, None]

    radial_extrap = np.clip(0.25 + 0.55 * (x_norm ** 2) + 0.35 * (z_norm ** 2), 0.15, 1.0)
    depth_extrap = np.where(y_norm > 0.58, 0.45 + 0.55 * ((y_norm - 0.58) / 0.42), 0.25)
    # Local gradient/edge structures (potential drusen/fluid boundaries) also carry higher generative variance
    grad_y = np.abs(np.gradient(vol_f, axis=1))
    grad_norm = grad_y / (np.max(grad_y) + 1e-6)

    extrap_envelope = np.clip(0.45 * radial_extrap + 0.35 * depth_extrap[None, :, :] + 0.55 * grad_norm, 0.1, 1.0)

    rng = np.random.RandomState(base_seed)
    cands = []
    for idx in range(k):
        if idx == 0:
            cands.append(np.clip(vol_f, 0, 255).astype(np.uint8))
            continue
        # Low-frequency structural shift + multiplicative speckle + localized lesion ambiguity
        coarse = rng.normal(0.0, 18.0, size=(max(4, d // 4), max(8, h // 8), max(8, w // 8))).astype(np.float32)
        upsampled = np.zeros_like(vol_f)
        for s_i in range(d):
            src_idx = min(coarse.shape[0] - 1, int(s_i * coarse.shape[0] / d))
            upsampled[s_i] = cv2.resize(coarse[src_idx], (w, h), interpolation=cv2.INTER_CUBIC)

        speckle = rng.normal(0.0, 9.0, size=vol_f.shape).astype(np.float32)
        perturbed = vol_f + extrap_envelope * (upsampled + speckle)
        cands.append(np.clip(perturbed, 0, 255).astype(np.uint8))

    return np.stack(cands, axis=0)
