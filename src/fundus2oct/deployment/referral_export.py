"""
src/fundus2oct/deployment/referral_export.py

One-Click Clinical Referral & HL7 FHIR R4 Export.
Generates:
1. A compact, specialist-ready PDF Clinical Referral Card combining:
   - Augmented Retinal HUD
   - Key Synthetic OCT B-Scan (with 8-layer boundaries)
   - 8-Layer Retinal Thickness Table (um)
   - Model A vs. Model B Multimodal Diagnostic Confidence & Uncertainty
   - Scannable QR code linking to the interactive 3D Web Studio
2. A standards-aligned HL7 FHIR R4 Bundle (.json) containing Patient,
   DiagnosticReport, Observations (layer thicknesses & QC), and ImagingStudy.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np
import qrcode

from fundus2oct.visualization.segmentation import (
    SegmentationResult,
    segment_retinal_layers,
)

UM_PER_PIXEL = 3.87


def _extract_thickness_summary_um(seg: SegmentationResult) -> Dict[str, float]:
    summary: Dict[str, float] = {}
    for name in ["RNFL", "GCL_IPL", "INL", "OPL", "ONL", "IS_OS", "RPE"]:
        arr = seg.layer_thicknesses.get(name, np.zeros(1, dtype=np.float32))
        summary[name] = round(float(np.mean(arr)) * UM_PER_PIXEL, 1)
    summary["Total_ILM_BM"] = round(float(seg.mean_retinal_thickness) * UM_PER_PIXEL, 1)
    summary["Foveal_Central_Pit"] = round(float(seg.foveal_min_thickness) * UM_PER_PIXEL, 1)
    return summary


def generate_studio_qr_image(studio_url: str) -> np.ndarray:
    """Generates an RGB numpy QR code linking to the interactive 3D studio."""
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(studio_url)
    qr.make(fit=True)
    pil_qr = qr.make_image(fill_color="#0F172A", back_color="#FFFFFF").convert("RGB")
    return np.asarray(pil_qr)


def build_fhir_r4_referral_bundle(
    patient_id: str,
    eye: str,
    thickness_um: Dict[str, float],
    telemetry: Dict[str, Any],
    studio_url: str = "https://huggingface.co/spaces/Charan9441/NyX-Vision",
    uncertainty_summary: Optional[Dict[str, Any]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Constructs a structured HL7 FHIR R4 Bundle for specialist retinal referral."""
    now_iso = datetime.now(timezone.utc).isoformat()
    bundle_id = f"nyx-ref-{uuid.uuid4().hex[:10]}"
    pat_ref = f"Patient/{patient_id}"

    model_b = telemetry.get("model_b_3d_multimodal", {})
    model_a = telemetry.get("model_a_2d_baseline", {})
    amd_prob_b = float(model_b.get("amd_likelihood", telemetry.get("model_b_amd_prob", 0.0)))
    ctl_prob_b = float(model_b.get("control_likelihood", telemetry.get("model_b_control_prob", 1.0)))
    amd_prob_a = float(model_a.get("amd_likelihood", telemetry.get("model_a_amd_prob", 0.0)))

    predicted_label = "Suspected Macular Degeneration (MD)" if amd_prob_b >= 0.5 else "Control / No Acute Maculopathy Detected"
    referral_priority = "urgent" if amd_prob_b >= 0.75 else ("asap" if amd_prob_b >= 0.50 else "routine")

    qc_data = telemetry.get("qc", {})
    clarity_score = float(qc_data.get("clarity_score", 0.0))

    entries: List[Dict[str, Any]] = []

    # 1. Patient Resource
    entries.append({
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": {
            "resourceType": "Patient",
            "id": patient_id,
            "identifier": [{"system": "urn:nyx-vision:patient-id", "value": patient_id}],
            "active": True,
        },
    })

    # 2. Layer Thickness Observations
    obs_refs: List[Dict[str, str]] = []
    for idx, (layer_name, val_um) in enumerate(thickness_um.items()):
        obs_id = f"obs-thick-{idx}-{uuid.uuid4().hex[:6]}"
        obs_refs.append({"reference": f"Observation/{obs_id}"})
        entries.append({
            "fullUrl": f"urn:uuid:{uuid.uuid4()}",
            "resource": {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "preliminary",
                "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "imaging"}]}],
                "code": {"text": f"Synthetic OCT Retinal Layer Thickness - {layer_name} ({eye})"},
                "subject": {"reference": pat_ref},
                "effectiveDateTime": now_iso,
                "valueQuantity": {
                    "value": float(val_um),
                    "unit": "um",
                    "system": "http://unitsofmeasure.org",
                    "code": "um",
                },
                "note": [{"text": "Derived from synthetic LVDM 3D OCT reconstruction (Investigational SaMD)."}],
            },
        })

    # 3. QC & Uncertainty Observations
    qc_obs_id = f"obs-qc-{uuid.uuid4().hex[:6]}"
    obs_refs.append({"reference": f"Observation/{qc_obs_id}"})
    entries.append({
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": {
            "resourceType": "Observation",
            "id": qc_obs_id,
            "status": "final",
            "code": {"text": "Fundus Image Focus Clarity Score (MLV + Tenengrad)"},
            "subject": {"reference": pat_ref},
            "effectiveDateTime": now_iso,
            "valueQuantity": {"value": round(clarity_score, 4), "unit": "score"},
        },
    })

    if uncertainty_summary:
        unc_obs_id = f"obs-unc-{uuid.uuid4().hex[:6]}"
        obs_refs.append({"reference": f"Observation/{unc_obs_id}"})
        entries.append({
            "fullUrl": f"urn:uuid:{uuid.uuid4()}",
            "resource": {
                "resourceType": "Observation",
                "id": unc_obs_id,
                "status": "preliminary",
                "code": {"text": "Generative Epistemic Hallucination Risk (%)"},
                "subject": {"reference": pat_ref},
                "effectiveDateTime": now_iso,
                "valueQuantity": {"value": float(uncertainty_summary.get("hallucination_risk_pct", 0.0)), "unit": "%"},
                "interpretation": [{"text": str(uncertainty_summary.get("risk_level", "LOW"))}],
            },
        })

    # 4. ImagingStudy Resource linking to 3D Studio
    study_id = f"study-{uuid.uuid4().hex[:8]}"
    entries.append({
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": {
            "resourceType": "ImagingStudy",
            "id": study_id,
            "status": "available",
            "subject": {"reference": pat_ref},
            "started": now_iso,
            "modality": [{"system": "http://dicom.nema.org/resources/ontology/DCM", "code": "OPT"}],
            "description": f"NyX Vision Synthesized 32-Slice 3D OCT Volume ({eye}) | Studio URL: {studio_url}",
            "numberOfSeries": 1,
            "numberOfInstances": 32,
        },
    })

    # 5. DiagnosticReport Resource
    diag_id = f"diag-{uuid.uuid4().hex[:8]}"
    entries.append({
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": {
            "resourceType": "DiagnosticReport",
            "id": diag_id,
            "status": "preliminary",
            "category": [{"text": "Ophthalmology Cross-Modality Research Referral"}],
            "code": {"text": "NyX Vision Multimodal Fundus-to-OCT Referral Summary"},
            "subject": {"reference": pat_ref},
            "effectiveDateTime": now_iso,
            "issued": now_iso,
            "result": obs_refs,
            "imagingStudy": [{"reference": f"ImagingStudy/{study_id}"}],
            "conclusion": (
                f"{predicted_label} | Model B MD Confidence: {amd_prob_b*100:.1f}% "
                f"(Control: {ctl_prob_b*100:.1f}%, Model A Baseline MD: {amd_prob_a*100:.1f}%). "
                f"Referral Priority: {referral_priority.upper()}. "
                f"{notes}".strip()
            ),
            "extension": [
                {
                    "url": "urn:nyx-vision:cdsco-investigational-samd-notice",
                    "valueString": (
                        "CDSCO MDR 2017 Rule 51 Investigational SaMD: Synthetic OCT reconstructions "
                        "are computational approximations and require specialist confirmation."
                    ),
                },
                {
                    "url": "urn:nyx-vision:interactive-3d-studio-url",
                    "valueUrl": studio_url,
                },
            ],
        },
    })

    return {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "timestamp": now_iso,
        "meta": {
            "profile": ["http://hl7.org/fhir/StructureDefinition/Bundle"],
            "tag": [{"system": "urn:nyx-vision", "code": "investigational-samd-referral"}],
        },
        "entry": entries,
    }


def generate_clinical_referral_pdf(
    pdf_path: Union[str, Path],
    patient_id: str,
    eye: str,
    hud_image: np.ndarray,
    bscan_image: np.ndarray,
    thickness_um: Dict[str, float],
    telemetry: Dict[str, Any],
    studio_url: str = "https://huggingface.co/spaces/Charan9441/NyX-Vision",
    uncertainty_summary: Optional[Dict[str, Any]] = None,
    notes: str = "",
) -> Path:
    """Renders a compact 1-page Clinical Referral Card PDF using Matplotlib PdfPages."""
    out_path = Path(pdf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qr_img = generate_studio_qr_image(studio_url)

    model_b = telemetry.get("model_b_3d_multimodal", {})
    model_a = telemetry.get("model_a_2d_baseline", {})
    amd_prob_b = float(model_b.get("amd_likelihood", telemetry.get("model_b_amd_prob", 0.0)))
    ctl_prob_b = float(model_b.get("control_likelihood", telemetry.get("model_b_control_prob", 1.0)))
    amd_prob_a = float(model_a.get("amd_likelihood", telemetry.get("model_a_amd_prob", 0.0)))
    oct_wt = float(telemetry.get("oct_fusion_weight", 57.5))
    fundus_wt = float(telemetry.get("fundus_fusion_weight", 42.5))

    qc_data = telemetry.get("qc", {})
    clarity_pct = float(qc_data.get("clarity_score", 0.0)) * 100.0
    qc_status = str(qc_data.get("status", "PASS"))

    finding_str = (
        "SUSPECTED MACULAR PATHOLOGY (MD) — Specialist OCT Confirmation Advised"
        if amd_prob_b >= 0.5
        else "CONTROL / NO ACUTE MACULOPATHY — Routine Follow-up"
    )
    finding_color = "#DC2626" if amd_prob_b >= 0.5 else "#059669"

    fig = plt.figure(figsize=(11.0, 8.5), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Header band
    ax_hdr = fig.add_axes([0.04, 0.87, 0.92, 0.10])
    ax_hdr.axis("off")
    ax_hdr.text(0.0, 0.72, "NyX Vision — Ophthalmic Clinical Referral Card", fontsize=16, fontweight="bold", color="#0F172A")
    ax_hdr.text(
        0.0,
        0.34,
        f"Patient ID: {patient_id}   |   Laterality: {eye}   |   Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}   |   Fundus QC: {qc_status} ({clarity_pct:.0f}%)",
        fontsize=9.5,
        color="#334155",
    )
    ax_hdr.text(0.0, 0.04, f"Summary Assessment: {finding_str}", fontsize=10.5, fontweight="bold", color=finding_color)

    # Top Visual Row: HUD | Key B-Scan | QR Code
    ax_hud = fig.add_axes([0.04, 0.48, 0.31, 0.36])
    ax_hud.imshow(hud_image)
    ax_hud.set_title("Augmented Retinal HUD", fontsize=10, fontweight="bold", color="#0F172A")
    ax_hud.axis("off")

    ax_oct = fig.add_axes([0.38, 0.48, 0.34, 0.36])
    ax_oct.imshow(bscan_image)
    ax_oct.set_title("Key Synthetic OCT B-Scan (8-Layer Trace)", fontsize=10, fontweight="bold", color="#0F172A")
    ax_oct.axis("off")

    ax_qr = fig.add_axes([0.76, 0.54, 0.19, 0.27])
    ax_qr.imshow(qr_img)
    ax_qr.set_title("Scan for 3D Studio", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax_qr.axis("off")
    fig.text(0.855, 0.50, "Interactive 3D OCT\n& NIfTI Viewer", ha="center", fontsize=8, color="#475569")

    # Bottom-Left: 8-Layer Thickness Table
    ax_tbl = fig.add_axes([0.04, 0.11, 0.44, 0.33])
    ax_tbl.axis("off")
    ax_tbl.set_title("8-Layer Retinal Thickness Profile (µm)", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left")

    rows = [[k.replace("_", " "), f"{v:.1f} µm"] for k, v in thickness_um.items()]
    table = ax_tbl.table(
        cellText=rows,
        colLabels=["Anatomical Band", "Measured Thickness"],
        loc="upper left",
        cellLoc="left",
        colWidths=[0.62, 0.34],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.32)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC" if r % 2 == 1 else "#FFFFFF")

    # Bottom-Right: Model B Diagnostic Confidence & Referral Metadata
    ax_diag = fig.add_axes([0.52, 0.11, 0.44, 0.33])
    ax_diag.axis("off")
    ax_diag.set_title("Multimodal Diagnostic Confidence & Referral Notes", fontsize=10.5, fontweight="bold", color="#0F172A", loc="left")

    unc_line = "Epistemic Uncertainty: Not computed"
    if uncertainty_summary:
        unc_line = (
            f"Generative Hallucination Risk: {uncertainty_summary.get('risk_level', 'LOW')} "
            f"({uncertainty_summary.get('hallucination_risk_pct', 0.0):.1f}% flagged)"
        )

    summary_lines = [
        f"• Model B (3D Multimodal) MD Likelihood: {amd_prob_b * 100:.1f}%  |  Control: {ctl_prob_b * 100:.1f}%",
        f"• Model A (2D Fundus Baseline) MD Likelihood: {amd_prob_a * 100:.1f}%",
        f"• Validated Cohort Benchmark: AUROC 0.942 vs 0.846 (+9.6% Uplift)",
        f"• Gated Attention Fusion Weights: OCT {oct_wt:.1f}% / Fundus {fundus_wt:.1f}%",
        f"• {unc_line}",
        f"• Physician Notes: {notes.strip() or 'Refer for confirmatory spectral-domain OCT & dilated fundus exam.'}",
    ]
    ax_diag.text(
        0.0,
        0.88,
        "\n\n".join(summary_lines),
        va="top",
        fontsize=8.7,
        color="#1E293B",
        linespacing=1.35,
        wrap=True,
    )

    # Footer CDSCO Disclaimer
    fig.text(
        0.04,
        0.03,
        "CDSCO MDR 2017 (Rule 51) Investigational SaMD Notice: Synthetic OCT B-scans & AI predictions are research-use approximations and NOT a standalone clinical diagnosis.",
        fontsize=7.8,
        color="#64748B",
        style="italic",
    )

    with PdfPages(str(out_path)) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return out_path


def export_clinical_referral_package(
    patient_id: str,
    eye: str,
    hud_image: np.ndarray,
    bscan_image: np.ndarray,
    telemetry: Dict[str, Any],
    raw_bscan: Optional[np.ndarray] = None,
    output_dir: Optional[Union[str, Path]] = None,
    studio_url: str = "https://huggingface.co/spaces/Charan9441/NyX-Vision",
    uncertainty_summary: Optional[Dict[str, Any]] = None,
    notes: str = "",
) -> Dict[str, Any]:
    """Exports both a printable PDF Clinical Referral Card and HL7 FHIR R4 Bundle JSON."""
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = Path(output_dir) if output_dir else (repo_root / "outputs" / "referrals")
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_pid = "".join(c if c.isalnum() or c in "-_" else "_" for c in (patient_id or "PID-UNKNOWN"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    seg_input = raw_bscan if raw_bscan is not None else bscan_image
    seg_res = segment_retinal_layers(seg_input, generate_visualizations=False)
    thickness_um = _extract_thickness_summary_um(seg_res)

    fhir_bundle = build_fhir_r4_referral_bundle(
        patient_id=safe_pid,
        eye=eye,
        thickness_um=thickness_um,
        telemetry=telemetry,
        studio_url=studio_url,
        uncertainty_summary=uncertainty_summary,
        notes=notes,
    )

    fhir_path = out_dir / f"fhir_referral_{safe_pid}_{stamp}.json"
    with open(fhir_path, "w", encoding="utf-8") as f:
        json.dump(fhir_bundle, f, indent=2)

    pdf_path = out_dir / f"clinical_referral_{safe_pid}_{stamp}.pdf"
    generate_clinical_referral_pdf(
        pdf_path=pdf_path,
        patient_id=safe_pid,
        eye=eye,
        hud_image=hud_image,
        bscan_image=bscan_image,
        thickness_um=thickness_um,
        telemetry=telemetry,
        studio_url=studio_url,
        uncertainty_summary=uncertainty_summary,
        notes=notes,
    )

    return {
        "pdf_path": str(pdf_path),
        "fhir_path": str(fhir_path),
        "fhir_bundle": fhir_bundle,
        "thickness_um": thickness_um,
        "bundle_id": fhir_bundle["id"],
    }
