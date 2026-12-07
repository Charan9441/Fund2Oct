"""
src/fundus2oct/visualization/disagreement.py

Generative Hallucination & Epistemic Uncertainty Heatmap Engine.
Computes pixel-wise cross-trajectory variance sigma^2(d, y, x) across K stochastic
diffusion candidates, separates fundus-anchored regions from extrapolated deep/peripheral
structures, and renders 2D B-scan overlays and 3D Plotly WebGL uncertainty maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    go = None
    PLOTLY_AVAILABLE = False


@dataclass
class EpistemicUncertaintyMap:
    """Quantified generative disagreement and hallucination risk telemetry."""
    variance_volume: np.ndarray          # (D, H, W) float32 raw pixel variance
    std_volume: np.ndarray               # (D, H, W) float32 pixel std dev
    normalized_uncertainty: np.ndarray   # (D, H, W) float32 in [0.0, 1.0]
    confidence_volume: np.ndarray        # (D, H, W) float32 = 1.0 - normalized_uncertainty
    anchor_weight_map: np.ndarray        # (D, H, W) float32 in [0.0, 1.0] (1 = strongly fundus-anchored)
    mean_uncertainty: float
    max_uncertainty: float
    anchored_confidence_pct: float
    hallucination_risk_pct: float
    risk_level: str                      # "LOW", "MODERATE", "HIGH"
    risk_threshold: float = 0.55
    num_candidates: int = 4
    metadata: Dict[str, Any] = field(default_factory=dict)


def compute_epistemic_uncertainty_map(
    candidates: np.ndarray,
    fundus_anchored_prior: bool = True,
    risk_threshold: float = 0.55,
) -> EpistemicUncertaintyMap:
    """Computes pixel-wise epistemic uncertainty and landmark-anchoring contrast.

    Args:
        candidates: Array of shape (K, D, H, W) or (K, H, W) across stochastic runs.
        fundus_anchored_prior: Weight uncertainty by optical depth & macular visibility
            (superficial retina/fovea has strong 2D fundus anchor; deep choroid/periphery
            relies more on generative extrapolation).
        risk_threshold: Normalized uncertainty cutoff [0, 1] flagging hallucination risk.

    Returns:
        EpistemicUncertaintyMap with 3D maps and summary safety statistics.
    """
    arr = np.asarray(candidates, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]  # (K, 1, H, W)
    if arr.ndim != 4 or arr.shape[0] < 2:
        raise ValueError(f"Expected candidates shape (K>=2, D, H, W), got {arr.shape}")

    k, d, h, w = arr.shape
    variance_vol = np.var(arr, axis=0)
    std_vol = np.sqrt(np.maximum(variance_vol, 0.0))

    # Build fundus-anchoring spatial confidence prior
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[None, :, None]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, None, :]
    z_norm = np.linspace(-1.0, 1.0, d, dtype=np.float32)[:, None, None]

    # Superficial retinal layers & central macular corridor are anchored by 2D fundus reflectance
    macular_anchor = np.exp(-1.6 * (x_norm ** 2 + 0.6 * (z_norm ** 2)))
    depth_anchor = np.exp(-3.2 * np.maximum(0.0, y_norm - 0.45) ** 2)
    anchor_weight = np.clip(0.35 + 0.65 * macular_anchor * depth_anchor, 0.05, 1.0)
    anchor_weight = np.broadcast_to(anchor_weight, (d, h, w)).copy()

    # Robust normalization using 98th percentile (falling back safely for constant tensors)
    scale_ref = float(np.percentile(std_vol, 98.5))
    if scale_ref < 1e-4:
        norm_unc = np.zeros_like(std_vol)
    else:
        norm_unc = np.clip(std_vol / max(scale_ref, 12.0), 0.0, 1.0)

    if fundus_anchored_prior:
        # Modulate slight baseline uncertainty upward where 2D depth cues are physically weak
        extrap_boost = (1.0 - anchor_weight) * 0.22
        norm_unc = np.clip(0.85 * norm_unc + extrap_boost, 0.0, 1.0)

    # Smooth slice-by-slice for clean clinical heatmap contours
    smoothed_unc = np.zeros_like(norm_unc)
    for i in range(d):
        smoothed_unc[i] = cv2.GaussianBlur(norm_unc[i], (7, 7), 1.5)

    confidence_vol = np.clip(1.0 - smoothed_unc, 0.0, 1.0)

    # Compute summary telemetry on active retinal band (middle 60% of axial depth)
    y_lo, y_hi = int(h * 0.22), int(h * 0.80)
    retinal_roi = smoothed_unc[:, y_lo:y_hi, :]
    mean_unc = float(np.mean(retinal_roi))
    max_unc = float(np.max(retinal_roi))
    risk_pct = float(np.mean(retinal_roi >= risk_threshold) * 100.0)
    anchored_conf_pct = float(np.mean(confidence_vol[:, y_lo:y_hi, :] * anchor_weight[:, y_lo:y_hi, :]) * 100.0)

    if risk_pct >= 25.0 or mean_unc >= 0.55:
        risk_level = "HIGH"
    elif risk_pct >= 10.0 or mean_unc >= 0.35:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    return EpistemicUncertaintyMap(
        variance_volume=variance_vol,
        std_volume=std_vol,
        normalized_uncertainty=smoothed_unc,
        confidence_volume=confidence_vol,
        anchor_weight_map=anchor_weight,
        mean_uncertainty=round(mean_unc, 4),
        max_uncertainty=round(max_unc, 4),
        anchored_confidence_pct=round(anchored_conf_pct, 1),
        hallucination_risk_pct=round(risk_pct, 1),
        risk_level=risk_level,
        risk_threshold=risk_threshold,
        num_candidates=k,
        metadata={
            "shape": [int(d), int(h), int(w)],
            "std_98th_pct": round(scale_ref, 3),
        },
    )


def overlay_uncertainty_on_bscan(
    bscan: np.ndarray,
    uncertainty_slice: np.ndarray,
    alpha: float = 0.48,
    risk_threshold: float = 0.55,
    show_legend: bool = True,
) -> np.ndarray:
    """Overlays epistemic uncertainty heatmap on a 2D OCT B-scan.

    Color coding:
      - Cool Teal / Cyan: Fundus-anchored, high cross-trajectory consistency
      - Amber / Red + Contours: High generative extrapolation / hallucination risk
    """
    gray = cv2.cvtColor(bscan, cv2.COLOR_RGB2GRAY) if bscan.ndim == 3 else bscan.copy()
    h, w = gray.shape[:2]
    unc = cv2.resize(np.asarray(uncertainty_slice, dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    unc = np.clip(unc, 0.0, 1.0)

    base_rgb = cv2.cvtColor(cv2.applyColorMap(gray.astype(np.uint8), cv2.COLORMAP_BONE), cv2.COLOR_BGR2RGB)
    unc_uint8 = np.clip(unc * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(unc_uint8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

    # Stronger blend in high-uncertainty zones, subtle in anchored zones
    blend_weight = np.clip(alpha * (0.35 + 0.85 * unc), 0.12, 0.78)[:, :, None]
    blended = np.clip(base_rgb.astype(np.float32) * (1.0 - blend_weight) + heat_rgb.astype(np.float32) * blend_weight, 0, 255).astype(np.uint8)

    # Highlight high hallucination-risk regions with dashed/solid amber-red contours
    risk_mask = (unc >= risk_threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(risk_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 18.0]
    if valid_contours:
        cv2.drawContours(blended, valid_contours, -1, (255, 75, 75), 1, lineType=cv2.LINE_AA)

    if show_legend:
        cv2.rectangle(blended, (6, 6), (w - 6, 26), (11, 13, 16), -1)
        cv2.putText(
            blended,
            f"Epistemic Uncertainty | Anchored (Blue/Teal) vs Extrapolated (Red >= {risk_threshold:.2f})",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.31,
            (230, 233, 238),
            1,
            lineType=cv2.LINE_AA,
        )

    return blended


def create_uncertainty_3d_figure(
    volume: np.ndarray,
    uncertainty_volume: np.ndarray,
    slice_y: int = 16,
    slice_x: int = 128,
    slice_z: int = 128,
    depth_scale: float = 2.0,
    downsample_factor: int = 2,
) -> Any:
    """Renders an interactive 3D WebGL Multi-Planar figure colored by epistemic uncertainty."""
    if not PLOTLY_AVAILABLE:
        raise ImportError("plotly is required for 3D uncertainty visualization.")

    d, h, w = volume.shape
    slice_y = int(np.clip(slice_y, 0, d - 1))
    slice_x = int(np.clip(slice_x, 0, w - 1))
    slice_z = int(np.clip(slice_z, 0, h - 1))

    unc_vol = np.clip(np.asarray(uncertainty_volume, dtype=np.float32), 0.0, 1.0)
    y_coords = np.linspace(0, w, d)
    unc_colorscale = [
        [0.0, "rgb(13, 148, 136)"],   # Anchored Teal
        [0.35, "rgb(56, 189, 248)"],  # Moderate Cyan
        [0.65, "rgb(245, 158, 11)"],  # Extrapolation Amber
        [1.0, "rgb(239, 68, 68)"],    # High Hallucination Risk Red
    ]

    fig = go.Figure()

    # 1. Transverse B-Scan Slice colored by Epistemic Uncertainty
    b_unc = cv2.resize(unc_vol[slice_y], (w // downsample_factor, h // downsample_factor))
    xb = np.linspace(0, w, b_unc.shape[1])
    zb = np.linspace(h * depth_scale, 0, b_unc.shape[0])
    XB, ZB = np.meshgrid(xb, zb)
    YB = np.full_like(XB, y_coords[slice_y])

    fig.add_trace(go.Surface(
        x=XB,
        y=YB,
        z=ZB,
        surfacecolor=b_unc,
        cmin=0.0,
        cmax=1.0,
        colorscale=unc_colorscale,
        colorbar=dict(title="Uncertainty σ", thickness=14, len=0.6, x=1.02),
        showscale=True,
        name=f"B-Scan Uncertainty #{slice_y:02d}",
        opacity=0.94,
    ))

    # 2. Sagittal Plane colored by Epistemic Uncertainty
    s_unc = cv2.resize(unc_vol[:, :, slice_x], (h // downsample_factor, d))
    ys = y_coords
    zs = np.linspace(h * depth_scale, 0, s_unc.shape[1])
    YS, ZS = np.meshgrid(ys, zs)
    XS = np.full_like(YS, slice_x)

    fig.add_trace(go.Surface(
        x=XS,
        y=YS,
        z=ZS,
        surfacecolor=s_unc.T,
        cmin=0.0,
        cmax=1.0,
        colorscale=unc_colorscale,
        showscale=False,
        name=f"Sagittal Uncertainty (X={slice_x})",
        opacity=0.86,
    ))

    # 3. Axial C-Scan Plane colored by Epistemic Uncertainty
    c_unc = cv2.resize(unc_vol[:, slice_z, :], (w // downsample_factor, d))
    xc = np.linspace(0, w, c_unc.shape[1])
    yc = y_coords
    XC, YC = np.meshgrid(xc, yc)
    ZC = np.full_like(XC, (h - slice_z) * depth_scale)

    fig.add_trace(go.Surface(
        x=XC,
        y=YC,
        z=ZC,
        surfacecolor=c_unc,
        cmin=0.0,
        cmax=1.0,
        colorscale=unc_colorscale,
        showscale=False,
        name=f"Axial Uncertainty (Z={slice_z})",
        opacity=0.80,
    ))

    fig.update_layout(
        title=dict(
            text=f"<b>3D Generative Epistemic Uncertainty Studio</b> — [B-Scan #{slice_y:02d}]",
            font=dict(color="#f8fafc", size=15),
            x=0.03,
            y=0.96,
        ),
        template="plotly_dark",
        scene=dict(
            xaxis=dict(title="Nasal-Temporal (X)", backgroundcolor="rgb(15, 23, 42)"),
            yaxis=dict(title="Superior-Inferior (Y)", backgroundcolor="rgb(15, 23, 42)"),
            zaxis=dict(title="Retinal Depth (Z)", backgroundcolor="rgb(15, 23, 42)"),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=depth_scale),
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.1), up=dict(x=0, y=0, z=1)),
        ),
        margin=dict(l=0, r=0, b=0, t=35),
        paper_bgcolor="rgb(15, 23, 42)",
        plot_bgcolor="rgb(15, 23, 42)",
    )
    return fig
