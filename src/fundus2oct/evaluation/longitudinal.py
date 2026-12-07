"""
src/fundus2oct/evaluation/longitudinal.py

Longitudinal Progression Tracking (Visit-over-Visit Retinal Thickness Delta).
Compares a patient's historical baseline OCT B-scan (e.g., PID-AP-101 from 6 months ago)
against the current synthetic/clinical scan to compute micron-level deltas (Delta um)
across all retinal layers and detect fluid accumulation or neuroretinal thinning trends.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.pyplot as plt
import numpy as np

from fundus2oct.visualization.segmentation import (
    SegmentationResult,
    segment_retinal_layers,
)

UM_PER_PIXEL = 3.87
TRACKED_LAYERS = ["RNFL", "GCL_IPL", "INL", "OPL", "ONL", "IS_OS", "RPE", "Total_ILM_BM"]


@dataclass
class VisitSnapshot:
    """Persisted single-visit retinal thickness and B-scan snapshot."""
    patient_id: str
    visit_id: str
    visit_date: str
    eye: str
    mean_thickness_um: float
    foveal_min_um: float
    layer_means_um: Dict[str, float]
    total_profile_um: List[float]
    bscan_path: Optional[str] = None
    clinical_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LayerDelta:
    """Visit-over-visit thickness delta for a single retinal layer."""
    layer_name: str
    baseline_um: float
    current_um: float
    delta_um: float
    pct_change: float
    trend: str  # "THICKENING", "THINNING", "STABLE"


@dataclass
class LongitudinalDeltaReport:
    """Complete longitudinal comparison between a baseline visit and current scan."""
    patient_id: str
    baseline_visit_id: str
    baseline_date: str
    current_date: str
    eye: str
    layer_deltas: List[LayerDelta]
    mean_total_delta_um: float
    foveal_min_delta_um: float
    progression_status: str   # "FLUID_ACCUMULATION", "ATROPHIC_THINNING", "MIXED_REMODELING", "STABLE"
    clinical_interpretation: str
    baseline_bscan: np.ndarray
    current_bscan: np.ndarray
    baseline_profile_um: np.ndarray
    current_profile_um: np.ndarray
    comparison_figure: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "baseline_visit_id": self.baseline_visit_id,
            "baseline_date": self.baseline_date,
            "current_date": self.current_date,
            "eye": self.eye,
            "mean_total_delta_um": round(self.mean_total_delta_um, 2),
            "foveal_min_delta_um": round(self.foveal_min_delta_um, 2),
            "progression_status": self.progression_status,
            "clinical_interpretation": self.clinical_interpretation,
            "layer_deltas": [asdict(d) for d in self.layer_deltas],
            "metadata": self.metadata,
        }


def _extract_layer_means_um(seg: SegmentationResult) -> Dict[str, float]:
    means: Dict[str, float] = {}
    for name in ["RNFL", "GCL_IPL", "INL", "OPL", "ONL", "IS_OS", "RPE"]:
        arr = seg.layer_thicknesses.get(name, np.zeros(1, dtype=np.float32))
        means[name] = round(float(np.mean(arr)) * UM_PER_PIXEL, 2)
    means["Total_ILM_BM"] = round(float(seg.mean_retinal_thickness) * UM_PER_PIXEL, 2)
    return means


def compute_longitudinal_delta(
    baseline_bscan: np.ndarray,
    current_bscan: np.ndarray,
    patient_id: str = "PID-AP-101",
    baseline_visit_id: str = "VISIT-BASELINE-6MO",
    baseline_date: str = "2026-06-07",
    current_date: Optional[str] = None,
    eye: str = "OD",
    thickening_thresh_um: float = 12.0,
    thinning_thresh_um: float = -10.0,
    render_figure: bool = True,
) -> LongitudinalDeltaReport:
    """Computes micron-level visit-over-visit thickness deltas across all retinal layers."""
    if current_date is None:
        current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    base_gray = cv2.cvtColor(baseline_bscan, cv2.COLOR_RGB2GRAY) if baseline_bscan.ndim == 3 else np.asarray(baseline_bscan, dtype=np.uint8)
    curr_gray = cv2.cvtColor(current_bscan, cv2.COLOR_RGB2GRAY) if current_bscan.ndim == 3 else np.asarray(current_bscan, dtype=np.uint8)

    if base_gray.shape != curr_gray.shape:
        base_gray = cv2.resize(base_gray, (curr_gray.shape[1], curr_gray.shape[0]), interpolation=cv2.INTER_CUBIC)

    seg_base = segment_retinal_layers(base_gray, generate_visualizations=True)
    seg_curr = segment_retinal_layers(curr_gray, generate_visualizations=True)

    base_means = _extract_layer_means_um(seg_base)
    curr_means = _extract_layer_means_um(seg_curr)

    layer_deltas: List[LayerDelta] = []
    for name in TRACKED_LAYERS:
        b_val = base_means.get(name, 0.0)
        c_val = curr_means.get(name, 0.0)
        delta = c_val - b_val
        pct = (delta / max(b_val, 1e-3)) * 100.0
        # Sub-layer threshold scaled proportionally vs total retina
        sub_thresh_up = thickening_thresh_um if name == "Total_ILM_BM" else max(3.5, thickening_thresh_um * 0.25)
        sub_thresh_dn = thinning_thresh_um if name == "Total_ILM_BM" else min(-3.0, thinning_thresh_um * 0.25)

        if delta >= sub_thresh_up:
            trend = "THICKENING"
        elif delta <= sub_thresh_dn:
            trend = "THINNING"
        else:
            trend = "STABLE"

        layer_deltas.append(
            LayerDelta(
                layer_name=name,
                baseline_um=round(b_val, 2),
                current_um=round(c_val, 2),
                delta_um=round(delta, 2),
                pct_change=round(pct, 1),
                trend=trend,
            )
        )

    mean_total_delta_um = round(curr_means["Total_ILM_BM"] - base_means["Total_ILM_BM"], 2)
    foveal_min_delta_um = round((seg_curr.foveal_min_thickness - seg_base.foveal_min_thickness) * UM_PER_PIXEL, 2)

    base_profile_um = seg_base.total_retinal_thickness * UM_PER_PIXEL
    curr_profile_um = seg_curr.total_retinal_thickness * UM_PER_PIXEL

    # Progression Classification
    max_focal_swell = float(np.max(curr_profile_um - base_profile_um))
    max_focal_thin = float(np.min(curr_profile_um - base_profile_um))

    if foveal_min_delta_um >= thickening_thresh_um or mean_total_delta_um >= thickening_thresh_um or max_focal_swell >= 25.0:
        if mean_total_delta_um <= thinning_thresh_um:
            progression_status = "MIXED_REMODELING"
            interp = (
                f"Mixed focal elevation (+{max_focal_swell:.1f} µm peak) alongside overall thinning "
                f"({mean_total_delta_um:+.1f} µm mean). Evaluate for subretinal fluid or drusenoid RPE elevation."
            )
        else:
            progression_status = "FLUID_ACCUMULATION"
            interp = (
                f"Macular thickening detected (Mean {mean_total_delta_um:+.1f} µm, Fovea {foveal_min_delta_um:+.1f} µm, "
                f"Peak focal +{max_focal_swell:.1f} µm). Pattern consistent with intraretinal/subretinal fluid accumulation or PED."
            )
    elif mean_total_delta_um <= thinning_thresh_um or foveal_min_delta_um <= thinning_thresh_um or max_focal_thin <= -22.0:
        progression_status = "ATROPHIC_THINNING"
        interp = (
            f"Progressive retinal thinning detected (Mean {mean_total_delta_um:+.1f} µm, Fovea {foveal_min_delta_um:+.1f} µm). "
            f"Monitor outer nuclear/RPE integrity for geographic atrophy or neuroretinal loss."
        )
    else:
        progression_status = "STABLE"
        interp = (
            f"Retinal laminar architecture remains stable within physiological tolerance "
            f"(Mean {mean_total_delta_um:+.1f} µm, Fovea {foveal_min_delta_um:+.1f} µm)."
        )

    fig_img = None
    if render_figure:
        fig_img = render_longitudinal_comparison_figure(
            seg_base=seg_base,
            seg_curr=seg_curr,
            baseline_bscan=base_gray,
            current_bscan=curr_gray,
            layer_deltas=layer_deltas,
            baseline_date=baseline_date,
            current_date=current_date,
            patient_id=patient_id,
        )

    return LongitudinalDeltaReport(
        patient_id=patient_id,
        baseline_visit_id=baseline_visit_id,
        baseline_date=baseline_date,
        current_date=current_date,
        eye=eye,
        layer_deltas=layer_deltas,
        mean_total_delta_um=mean_total_delta_um,
        foveal_min_delta_um=foveal_min_delta_um,
        progression_status=progression_status,
        clinical_interpretation=interp,
        baseline_bscan=base_gray,
        current_bscan=curr_gray,
        baseline_profile_um=base_profile_um,
        current_profile_um=curr_profile_um,
        comparison_figure=fig_img,
        metadata={
            "max_focal_thickening_um": round(max_focal_swell, 2),
            "max_focal_thinning_um": round(max_focal_thin, 2),
            "um_per_pixel": UM_PER_PIXEL,
        },
    )


def render_longitudinal_comparison_figure(
    seg_base: SegmentationResult,
    seg_curr: SegmentationResult,
    baseline_bscan: np.ndarray,
    current_bscan: np.ndarray,
    layer_deltas: List[LayerDelta],
    baseline_date: str,
    current_date: str,
    patient_id: str,
) -> np.ndarray:
    """Renders a 2x2 diagnostic progression figure (Baseline, Current, Profile Overlay, Delta Bar)."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=130)
    fig.patch.set_facecolor("#0B0D10")

    base_ov = seg_base.overlay_image if seg_base.overlay_image is not None else cv2.cvtColor(baseline_bscan, cv2.COLOR_GRAY2RGB)
    curr_ov = seg_curr.overlay_image if seg_curr.overlay_image is not None else cv2.cvtColor(current_bscan, cv2.COLOR_GRAY2RGB)

    axes[0, 0].imshow(base_ov)
    axes[0, 0].set_title(f"Baseline Visit ({baseline_date}) — {patient_id}", fontsize=10, fontweight="bold", color="#94A3B8")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(curr_ov)
    axes[0, 1].set_title(f"Current Visit ({current_date}) — {patient_id}", fontsize=10, fontweight="bold", color="#2DD4BF")
    axes[0, 1].axis("off")

    # Bottom-left: Total thickness profile comparison
    ax_prof = axes[1, 0]
    ax_prof.set_facecolor("#12151A")
    x_px = np.arange(len(seg_base.total_retinal_thickness))
    b_prof = seg_base.total_retinal_thickness * UM_PER_PIXEL
    c_prof = seg_curr.total_retinal_thickness * UM_PER_PIXEL

    ax_prof.plot(x_px, b_prof, color="#94A3B8", linestyle="--", linewidth=1.6, label=f"Baseline ({baseline_date})")
    ax_prof.plot(x_px, c_prof, color="#2DD4BF", linewidth=2.0, label=f"Current ({current_date})")
    ax_prof.fill_between(x_px, b_prof, c_prof, where=(c_prof >= b_prof), color="#F59E0B", alpha=0.28, label="Thickening (+Δ µm)")
    ax_prof.fill_between(x_px, b_prof, c_prof, where=(c_prof < b_prof), color="#EF4444", alpha=0.28, label="Thinning (-Δ µm)")
    ax_prof.set_title("ILM–BM Transverse Thickness Profile (µm)", fontsize=10, fontweight="bold", color="#E6E9EE")
    ax_prof.set_xlabel("B-Scan Lateral Position (px)", fontsize=8.5, color="#8B93A1")
    ax_prof.set_ylabel("Thickness (µm)", fontsize=8.5, color="#8B93A1")
    ax_prof.legend(loc="upper right", fontsize=7.5, framealpha=0.6)
    ax_prof.grid(alpha=0.18)

    # Bottom-right: 8-Layer Delta bar chart
    ax_bar = axes[1, 1]
    ax_bar.set_facecolor("#12151A")
    names = [d.layer_name for d in layer_deltas]
    deltas = [d.delta_um for d in layer_deltas]
    colors = [
        "#F59E0B" if d.trend == "THICKENING" else ("#EF4444" if d.trend == "THINNING" else "#10B981")
        for d in layer_deltas
    ]
    y_pos = np.arange(len(names))
    ax_bar.barh(y_pos, deltas, color=colors, height=0.62, edgecolor="#1E232B")
    ax_bar.axvline(0.0, color="#CBD5E1", linewidth=1.0, linestyle="-")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(names, fontsize=8.5, color="#E6E9EE")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Thickness Delta Δ (µm)", fontsize=8.5, color="#8B93A1")
    ax_bar.set_title("8-Layer Visit-over-Visit Delta (Δ µm)", fontsize=10, fontweight="bold", color="#E6E9EE")
    ax_bar.grid(axis="x", alpha=0.18)

    for idx, val in enumerate(deltas):
        ha = "left" if val >= 0 else "right"
        offset = 0.6 if val >= 0 else -0.6
        ax_bar.text(val + offset, idx, f"{val:+.1f} µm", va="center", ha=ha, fontsize=7.5, color="#E6E9EE")

    plt.tight_layout(pad=1.6)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())
    img_rgb = buf[:, :, :3].copy()
    plt.close(fig)
    return img_rgb


def format_longitudinal_html(report: LongitudinalDeltaReport) -> str:
    """Formats a clinical longitudinal progression HTML card."""
    badge_map = {
        "FLUID_ACCUMULATION": ("pill-warn", "Fluid Accumulation / Thickening"),
        "ATROPHIC_THINNING": ("pill-fail", "Atrophic Thinning Trend"),
        "MIXED_REMODELING": ("pill-warn", "Mixed Retinal Remodeling"),
        "STABLE": ("pill-pass", "Morphologically Stable"),
    }
    pill_cls, pill_txt = badge_map.get(report.progression_status, ("pill-cyan", report.progression_status))

    rows_html = ""
    for d in report.layer_deltas:
        color = "#F59E0B" if d.trend == "THICKENING" else ("#EF4444" if d.trend == "THINNING" else "#10B981")
        rows_html += f"""
        <tr>
            <td style="padding: 5px 8px; font-weight: 600; color: #E6E9EE;">{d.layer_name}</td>
            <td style="padding: 5px 8px; color: #94A3B8;">{d.baseline_um:.1f} µm</td>
            <td style="padding: 5px 8px; color: #E6E9EE;">{d.current_um:.1f} µm</td>
            <td style="padding: 5px 8px; font-weight: 700; color: {color};">{d.delta_um:+.1f} µm ({d.pct_change:+.1f}%)</td>
            <td style="padding: 5px 8px; font-size: 11px; color: {color};">{d.trend}</td>
        </tr>
        """

    return f"""
    <div class="card-telemetry" style="border-left: 4px solid #2DD4BF;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
            <span style="font-weight: 700; font-size: 1.0rem; color: #f8fafc;">
                Longitudinal Progression ({report.patient_id} &bull; {report.eye})
            </span>
            <span class="status-pill {pill_cls}">{pill_txt}</span>
        </div>
        <div style="font-size: 12px; color: #cbd5e1; margin-bottom: 10px;">
            <b>Baseline:</b> {report.baseline_date} ({report.baseline_visit_id}) &rarr; <b>Current:</b> {report.current_date}<br/>
            {report.clinical_interpretation}
        </div>
        <div class="metrics-grid" style="margin-bottom: 10px;">
            <div class="metric-item">
                <div class="metric-label">Mean Retinal Delta</div>
                <div class="metric-value">{report.mean_total_delta_um:+.1f} µm</div>
                <div class="metric-sub">ILM to BM</div>
            </div>
            <div class="metric-item">
                <div class="metric-label">Foveal Central Delta</div>
                <div class="metric-value">{report.foveal_min_delta_um:+.1f} µm</div>
                <div class="metric-sub">Central Macular Pit</div>
            </div>
        </div>
        <div style="overflow-x: auto;">
            <table style="width: 100%; border-collapse: collapse; font-size: 12px;">
                <thead>
                    <tr style="border-bottom: 1px solid #1E232B; color: #8B93A1; text-align: left;">
                        <th style="padding: 5px 8px;">Layer</th>
                        <th style="padding: 5px 8px;">Baseline</th>
                        <th style="padding: 5px 8px;">Current</th>
                        <th style="padding: 5px 8px;">Delta (&Delta; µm)</th>
                        <th style="padding: 5px 8px;">Trend</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
    </div>
    """


class LongitudinalPatientStore:
    """Manages persisted longitudinal baseline visits and built-in reference cases."""

    def __init__(self, store_dir: Optional[Union[str, Path]] = None):
        repo_root = Path(__file__).resolve().parents[3]
        self.store_dir = Path(store_dir) if store_dir else (repo_root / "outputs" / "longitudinal_history")
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.store_dir / "visits.json"
        self.visits: List[VisitSnapshot] = []
        self._load_or_seed()

    def _load_or_seed(self) -> None:
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.visits = [VisitSnapshot(**v) for v in raw]
                if self.visits:
                    return
            except Exception:
                self.visits = []

        # Seed realistic 6-month baseline records for immediate studio testing
        six_mo_ago = (datetime.now(timezone.utc) - timedelta(days=182)).strftime("%Y-%m-%d")
        twelve_mo_ago = (datetime.now(timezone.utc) - timedelta(days=365)).strftime("%Y-%m-%d")

        seed_specs = [
            ("PID-AP-101", "VISIT-AP101-6MO", six_mo_ago, "OD", "CONTROL", 42, "6-month prior baseline (Normal foveal contour)"),
            ("PID-AMD-204", "VISIT-AMD204-12MO", twelve_mo_ago, "OS", "MD", 107, "12-month prior baseline (Early sub-RPE drusen)"),
        ]

        for pid, vid, vdate, eye, cls_hint, seed_val, note in seed_specs:
            bscan = self._synthesize_baseline_bscan(class_hint=cls_hint, seed=seed_val)
            b_path = self.store_dir / f"{pid}_{vid}.png"
            cv2.imwrite(str(b_path), bscan)
            seg = segment_retinal_layers(bscan, generate_visualizations=False)
            means = _extract_layer_means_um(seg)
            self.visits.append(
                VisitSnapshot(
                    patient_id=pid,
                    visit_id=vid,
                    visit_date=vdate,
                    eye=eye,
                    mean_thickness_um=means["Total_ILM_BM"],
                    foveal_min_um=round(float(seg.foveal_min_thickness) * UM_PER_PIXEL, 2),
                    layer_means_um=means,
                    total_profile_um=[round(float(x) * UM_PER_PIXEL, 2) for x in seg.total_retinal_thickness],
                    bscan_path=str(b_path),
                    clinical_note=note,
                )
            )
        self._save()

    def _synthesize_baseline_bscan(self, class_hint: str = "CONTROL", seed: int = 42) -> np.ndarray:
        """Synthesizes a clean deterministic baseline B-scan when no external file is provided."""
        try:
            from outputs.demo_assets.clinical_turing_test import _synthesize_high_fidelity_oct
            pathology = "Normal Macula" if class_hint == "CONTROL" else "Dry AMD (Drusen)"
            return _synthesize_high_fidelity_oct(seed=seed, is_synthetic_style=True, pathology=pathology)
        except Exception:
            h, w = 256, 256
            x = np.linspace(-1.0, 1.0, w)
            img = np.full((h, w), 12, dtype=np.float32)
            ilm = 108.0 + 16.0 * np.exp(-((x / 0.28) ** 2))
            rpe = ilm + 46.0 - 10.0 * np.exp(-((x / 0.35) ** 2))
            for col in range(w):
                img[int(ilm[col]):int(rpe[col]), col] = 75.0
                img[int(ilm[col]) - 1:int(ilm[col]) + 2, col] = 160.0
                img[int(rpe[col]) - 2:int(rpe[col]) + 3, col] = 220.0
            return np.clip(img, 0, 255).astype(np.uint8)

    def _save(self) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump([v.to_dict() for v in self.visits], f, indent=2)

    def list_baseline_choices(self) -> List[str]:
        return [f"{v.patient_id} | {v.visit_date} | {v.eye} ({v.visit_id})" for v in self.visits]

    def get_visit_by_label(self, label: str) -> Optional[VisitSnapshot]:
        for v in self.visits:
            if v.visit_id in label or f"{v.patient_id} | {v.visit_date} | {v.eye}" == label:
                return v
        return self.visits[0] if self.visits else None

    def load_visit_bscan(self, visit: VisitSnapshot) -> np.ndarray:
        if visit.bscan_path and Path(visit.bscan_path).exists():
            img = cv2.imread(visit.bscan_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                return img
        return self._synthesize_baseline_bscan()

    def save_visit(
        self,
        patient_id: str,
        bscan: np.ndarray,
        eye: str = "OD",
        visit_date: Optional[str] = None,
        clinical_note: str = "Studio Synthesized OCT Visit",
    ) -> VisitSnapshot:
        visit_date = visit_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        visit_id = f"VISIT-{patient_id.replace(' ', '')}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        gray = cv2.cvtColor(bscan, cv2.COLOR_RGB2GRAY) if bscan.ndim == 3 else np.asarray(bscan, dtype=np.uint8)
        b_path = self.store_dir / f"{patient_id}_{visit_id}.png"
        cv2.imwrite(str(b_path), gray)

        seg = segment_retinal_layers(gray, generate_visualizations=False)
        means = _extract_layer_means_um(seg)
        snap = VisitSnapshot(
            patient_id=patient_id,
            visit_id=visit_id,
            visit_date=visit_date,
            eye=eye,
            mean_thickness_um=means["Total_ILM_BM"],
            foveal_min_um=round(float(seg.foveal_min_thickness) * UM_PER_PIXEL, 2),
            layer_means_um=means,
            total_profile_um=[round(float(x) * UM_PER_PIXEL, 2) for x in seg.total_retinal_thickness],
            bscan_path=str(b_path),
            clinical_note=clinical_note,
        )
        self.visits.append(snap)
        self._save()
        return snap
