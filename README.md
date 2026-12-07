# NyX Vision: Fundus-to-OCT Synthesis & Ophthalmic Studio

> **Transforming 2D Color Retinal Fundus Photographs into 3D Optical Coherence Tomography (OCT) Volumes and Multi-Planar B-Scans.**

[![Python Version](https://img.shields.io/badge/Python-3.12%20%7C%203.14-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gradio UI](https://img.shields.io/badge/Interface-Gradio%20Web%20Studio-FF7C00.svg?style=flat&logo=gradio&logoColor=white)](https://gradio.app/)
[![Plotly 3D](https://img.shields.io/badge/Visualization-Plotly%203D-3F4F75.svg?style=flat&logo=plotly&logoColor=white)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-Research%20Only-lightgrey.svg)](#disclaimer)

---

## 👥 Project Team & Live Deployment

- **Team Leader**: Rachana Reddy Bodimalla
- **Team Members**: Jyothi Mahato, Lakshmi Charan Sai Akula
- **Live Deployed Studio**: `[Deployed Link Coming Soon — Add URL Here]`

---

## 🌟 Visual Showcase

<div align="center">
  <img src="outputs/demo_assets/real_vs_synthetic_oct_comparison.png" alt="Real vs Synthetic OCT Comparison" width="95%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.5);" />
  <p><em>Figure 1: Real Clinical OCT B-Scan vs. NyX Vision Synthesized OCT B-Scan.</em></p>
</div>

<div align="center">
  <img src="outputs/demo_assets/retinal_landmark_focus_detection.png" alt="Dual-Path CLAHE Landmark Detection" width="95%" style="border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.5);" />
  <p><em>Figure 2: Dual-Path CLAHE Landmark Detection (Optic Disc, Macula/Fovea, and Focus Screening).</em></p>
</div>

---

## ✨ Key Features

- **Fundus QC & Auto-Capture**: Focus screening (MLV + Tenengrad), Optic Disc/Macula localization, directional retake guidance, and an offline-first camp queue (`outputs/offline_queue/`).
- **2D & 3D OCT Synthesis**: Conditional Latent Diffusion (`Fundus2OCTPipeline`) generating 32-slice 3D OCT volumes with `.nii.gz` export and interactive Plotly 3D WebGL viewing.
- **8-Layer Segmentation & Longitudinal Tracking**: Automated retinal layer tracing and visit-over-visit thickness delta ($\Delta\,\mu\text{m}$) comparison.
- **Generative Uncertainty Overlays**: Multi-seed (`K=4`) epistemic uncertainty heatmaps highlighting fundus-anchored regions vs. generative extrapolation.
- **Multimodal Diagnostics & Referral Export**: Model A (Fundus) vs. Model B (Fundus + Synthetic OCT) classification, 1-click PDF Referral Card + HL7 FHIR R4 export, and Telugu voice reports.
- **Clinical Turing Test**: Blinded single-scan and side-by-side Real vs. Synthetic OCT evaluation with consensus audit telemetry.

Interactive architecture map: [`outputs/demo_assets/nyx_vision_interactive_workflow.html`](file:///outputs/demo_assets/nyx_vision_interactive_workflow.html)

---

## 📁 Project Structure

| Path | Purpose |
| :--- | :--- |
| [`app.py`](file:///app.py) | Gradio interactive web studio |
| [`generate_oct.py`](file:///generate_oct.py) | CLI for single & batch 3D OCT synthesis |
| [`configs/default.yaml`](file:///configs/default.yaml) | Model, preprocessing, and evaluation settings |
| `src/fundus2oct/data/` | QC, CLAHE preprocessing, auto-capture, offline queue, pairing |
| `src/fundus2oct/models/` | OCT VAE, EyeFound encoder, conditional diffusion, classifiers |
| `src/fundus2oct/inference/` | Volume generation & multi-seed candidate sampling |
| `src/fundus2oct/visualization/` | 3D WebGL viewer, 2D B-scan viewer, 8-layer segmentation, uncertainty overlays |
| `src/fundus2oct/evaluation/` | Metrics, Grad-CAM, MC Dropout uncertainty, longitudinal tracking, bias checks |
| `src/fundus2oct/deployment/` | ONNX/INT8 export and PDF/FHIR R4 referral generator |
| `tests/` | Automated unit & integration test suite |

---

## 🚀 Quickstart

```powershell
git clone https://github.com/Charan9441/Fund2Oct.git
cd Fund2Oct/Func2Oct
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v tests/
python app.py
```

---

## ⚖️ Disclaimer

> [!WARNING]
> **Research Use Only — Not a Diagnostic Device.**
> All synthetic OCT scans and AI predictions are computational research approximations and must **never** be used as a substitute for clinical OCT imaging or professional ophthalmic diagnosis.
