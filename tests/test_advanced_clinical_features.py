"""
tests/test_advanced_clinical_features.py

Unit and integration tests covering all 5 newly added clinical capabilities:
1. Generative Hallucination & Epistemic Uncertainty Overlays (2D & 3D)
2. Longitudinal Progression Tracking (Visit-over-Visit Delta in um)
3. Actionable Retake Guidance & Edge-Device Offline Screening Queue
4. One-Click Clinical Referral PDF & HL7 FHIR R4 Bundle Export
5. Clinical Turing Test Side-by-Side Pair Mode & Audit Flywheel
"""

import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from fundus2oct.data.auto_capture import AutoCaptureEngine, create_demo_fundus
from fundus2oct.data.offline_queue import OfflineScreeningQueue
from fundus2oct.deployment.referral_export import (
    build_fhir_r4_referral_bundle,
    export_clinical_referral_package,
)
from fundus2oct.evaluation.longitudinal import (
    LongitudinalPatientStore,
    TRACKED_LAYERS,
    compute_longitudinal_delta,
    format_longitudinal_html,
)
from fundus2oct.inference.candidates import build_perturbation_candidates_from_volume
from fundus2oct.visualization.disagreement import (
    compute_epistemic_uncertainty_map,
    create_uncertainty_3d_figure,
    overlay_uncertainty_on_bscan,
)
from outputs.demo_assets.clinical_turing_test import ClinicalTuringTestSession


def _make_synthetic_oct_volume(num_slices: int = 8, h: int = 256, w: int = 256) -> np.ndarray:
    vol = np.full((num_slices, h, w), 14, dtype=np.uint8)
    x = np.linspace(-1.0, 1.0, w)
    ilm = (108.0 + 16.0 * np.exp(-((x / 0.28) ** 2))).astype(np.int32)
    rpe = (ilm + 46 - (10.0 * np.exp(-((x / 0.35) ** 2)))).astype(np.int32)
    for s in range(num_slices):
        for col in range(w):
            vol[s, ilm[col]:rpe[col], col] = 80
            vol[s, ilm[col] - 1:ilm[col] + 2, col] = 165
            vol[s, rpe[col] - 2:rpe[col] + 3, col] = 225
    return vol


def test_generative_uncertainty_map_and_overlays():
    vol = _make_synthetic_oct_volume(num_slices=8)
    cands = build_perturbation_candidates_from_volume(vol, num_candidates=4, base_seed=42)
    assert cands.shape == (4, 8, 256, 256)

    unc_map = compute_epistemic_uncertainty_map(cands, fundus_anchored_prior=True)
    assert unc_map.normalized_uncertainty.shape == (8, 256, 256)
    assert 0.0 <= unc_map.mean_uncertainty <= 1.0
    assert 0.0 <= unc_map.hallucination_risk_pct <= 100.0
    assert unc_map.risk_level in ("LOW", "MODERATE", "HIGH")

    overlay_2d = overlay_uncertainty_on_bscan(vol[4], unc_map.normalized_uncertainty[4])
    assert overlay_2d.shape == (256, 256, 3)
    assert overlay_2d.dtype == np.uint8

    fig_3d = create_uncertainty_3d_figure(vol, unc_map.normalized_uncertainty, slice_y=4)
    assert len(fig_3d.data) >= 3


def test_longitudinal_progression_delta_and_store(tmp_path):
    store = LongitudinalPatientStore(store_dir=tmp_path / "longitudinal")
    choices = store.list_baseline_choices()
    assert len(choices) >= 2
    assert any("PID-AP-101" in c for c in choices)

    baseline_visit = store.get_visit_by_label("PID-AP-101")
    assert baseline_visit is not None
    base_bscan = store.load_visit_bscan(baseline_visit)

    # Simulate macular thickening (+20 px swelling near fovea)
    curr_bscan = base_bscan.copy()
    h, w = curr_bscan.shape[:2]
    x = np.linspace(-1.0, 1.0, w)
    swell = (16.0 * np.exp(-((x / 0.35) ** 2))).astype(np.int32)
    shifted = np.zeros_like(curr_bscan)
    for col in range(w):
        sh = int(swell[col])
        shifted[:130, col] = curr_bscan[:130, col]
        shifted[130 + sh:, col] = curr_bscan[130:h - sh, col]
        shifted[128:130 + sh, col] = 55
    curr_bscan = shifted

    report = compute_longitudinal_delta(
        baseline_bscan=base_bscan,
        current_bscan=curr_bscan,
        patient_id="PID-AP-101",
        render_figure=True,
    )
    assert len(report.layer_deltas) == len(TRACKED_LAYERS)
    assert report.comparison_figure is not None
    assert report.comparison_figure.ndim == 3
    assert report.mean_total_delta_um > 0.0
    assert report.progression_status in ("FLUID_ACCUMULATION", "MIXED_REMODELING")

    html = format_longitudinal_html(report)
    assert "PID-AP-101" in html
    assert "Delta" in html

    saved = store.save_visit("PID-TEST-77", curr_bscan, eye="OS")
    assert saved.patient_id == "PID-TEST-77"
    assert len(store.list_baseline_choices()) >= 3


def test_actionable_retake_guidance_and_offline_queue(tmp_path):
    engine = AutoCaptureEngine(min_clarity_score=0.50, required_consecutive_frames=3)

    # Test blurred / misaligned frame produces actionable guidance
    blurred = create_demo_fundus(blur_level=3.5, disc_x=65, disc_y=70)
    decision = engine.process_frame(blurred, draw_overlay=True)
    assert decision.should_capture is False
    assert decision.actionable_guidance is not None
    assert decision.actionable_guidance.requires_retake is True
    assert len(decision.actionable_guidance.primary_instruction) > 10

    # Test underexposed dark frame triggers illumination guidance
    dark = (create_demo_fundus(blur_level=0.0) * 0.18).astype(np.uint8)
    dark_dec = engine.process_frame(dark, draw_overlay=False)
    assert dark_dec.actionable_guidance is not None
    assert dark_dec.actionable_guidance.illumination_status == "UNDEREXPOSED"

    # Test Offline Queue enqueue + sync
    queue = OfflineScreeningQueue(queue_dir=tmp_path / "offline_q")
    c1 = queue.enqueue_capture(
        frame=blurred,
        patient_id="PID-CAMP-501",
        eye="OD",
        clarity_score=decision.metrics["clarity_score"],
        qc_passed=False,
        retake_guidance=decision.actionable_guidance.primary_instruction,
        offline_mode=True,
    )
    assert c1.sync_status == "QUEUED_OFFLINE"
    assert len(queue.get_pending_cases()) == 1

    sync_res = queue.sync_pending()
    assert sync_res["synced_count"] == 1
    assert sync_res["remaining_offline"] == 0
    assert "SYNCED" in queue.format_queue_markdown()


def test_clinical_referral_pdf_and_fhir_export(tmp_path):
    vol = _make_synthetic_oct_volume(num_slices=4)
    hud = create_demo_fundus(blur_level=0.0)
    telemetry = {
        "model_a_2d_baseline": {"amd_likelihood": 0.24, "control_likelihood": 0.76},
        "model_b_3d_multimodal": {"amd_likelihood": 0.89, "control_likelihood": 0.11},
        "oct_fusion_weight": 59.2,
        "fundus_fusion_weight": 40.8,
        "qc": {"status": "PASS", "clarity_score": 0.91},
    }

    pkg = export_clinical_referral_package(
        patient_id="PID-REF-900",
        eye="OD",
        hud_image=hud,
        bscan_image=np.stack([vol[2]] * 3, axis=-1),
        raw_bscan=vol[2],
        telemetry=telemetry,
        output_dir=tmp_path / "referrals",
        uncertainty_summary={"risk_level": "LOW", "hallucination_risk_pct": 4.2},
        notes="Refer to retina clinic for SD-OCT confirmation.",
    )

    pdf_path = Path(pkg["pdf_path"])
    fhir_path = Path(pkg["fhir_path"])
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000
    assert fhir_path.exists()

    with open(fhir_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    assert bundle["resourceType"] == "Bundle"
    resource_types = {e["resource"]["resourceType"] for e in bundle["entry"]}
    assert {"Patient", "Observation", "ImagingStudy", "DiagnosticReport"}.issubset(resource_types)


def test_clinical_turing_pair_mode_and_flywheel(tmp_path):
    # Copy samples or use isolated assets_dir
    assets_dir = tmp_path / "turing_assets"
    session = ClinicalTuringTestSession(assets_dir=assets_dir)
    session.audit_dir = tmp_path / "eval_reports"
    session.audit_dir.mkdir(parents=True, exist_ok=True)
    session.audit_flywheel_json = session.audit_dir / "turing_audit_flywheel.json"
    session.audit_flywheel_csv = session.audit_dir / "turing_audit_flywheel.csv"

    pair = session.get_blind_pair()
    assert pair is not None
    assert Path(pair["left_image_path"]).exists()
    assert Path(pair["right_image_path"]).exists()

    res1 = session.submit_pair_evaluation(
        left_case_id=pair["left_case_id"],
        right_case_id=pair["right_case_id"],
        chosen_real_side="Scan A (Left) is Real OCT",
        left_realism_score=5,
        right_realism_score=4,
        reader_role="Retinal Specialist",
        reader_id="dr_rao",
    )
    assert res1["true_real_side"] in ("Left", "Right")
    assert session.audit_flywheel_json.exists()
    assert session.audit_flywheel_csv.exists()

    # Second reader votes on the same pair -> multi-reader consensus
    res2 = session.submit_pair_evaluation(
        left_case_id=pair["left_case_id"],
        right_case_id=pair["right_case_id"],
        chosen_real_side="Scan A (Left) is Real OCT",
        left_realism_score=4,
        right_realism_score=4,
        reader_role="General Ophthalmologist",
        reader_id="dr_priya",
    )
    consensus = res2["flywheel_summary"]["consensus_flywheel"]
    assert consensus["multi_reader_cases"] >= 2
    assert consensus["inter_rater_consensus_pct"] == 100.0

    chart = session.render_flywheel_chart()
    assert chart.ndim == 3 and chart.shape[2] == 3
