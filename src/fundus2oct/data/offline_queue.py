"""
src/fundus2oct/data/offline_queue.py

Edge-Device / Offline-First Screening Queue for Rural Ophthalmic Camps.
Stores fundus captures, QC metrics, and actionable retake instructions locally
when internet connectivity is unavailable, then batch-syncs pending cases once
network connectivity returns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import uuid

import cv2
import numpy as np
from PIL import Image


@dataclass
class QueuedScreeningCase:
    """Single locally persisted screening capture awaiting cloud/studio sync."""
    queue_id: str
    patient_id: str
    eye: str
    captured_at: str
    image_path: str
    qc_status: str              # "PASS", "WARNING", "NEEDS_RETAKE"
    clarity_score: float
    retake_guidance: str
    sync_status: str = "QUEUED_OFFLINE"  # "QUEUED_OFFLINE", "SYNCED"
    synced_at: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OfflineScreeningQueue:
    """Local-first persistent queue for edge screening devices."""

    def __init__(self, queue_dir: Optional[Union[str, Path]] = None):
        repo_root = Path(__file__).resolve().parents[3]
        self.queue_dir = Path(queue_dir) if queue_dir else (repo_root / "outputs" / "offline_queue")
        self.captures_dir = self.queue_dir / "captures"
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.queue_dir / "queue_manifest.json"
        self.cases: List[QueuedScreeningCase] = []
        self._load()

    def _load(self) -> None:
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.cases = [QueuedScreeningCase(**item) for item in raw]
            except Exception:
                self.cases = []

    def _save(self) -> None:
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.cases], f, indent=2)

    def enqueue_capture(
        self,
        frame: Union[np.ndarray, Image.Image],
        patient_id: str = "PID-CAMP-001",
        eye: str = "OD",
        clarity_score: float = 0.0,
        qc_passed: bool = True,
        retake_guidance: str = "Quality optimal",
        offline_mode: bool = True,
        notes: str = "",
    ) -> QueuedScreeningCase:
        """Saves a screening frame and metadata to the local edge queue."""
        if isinstance(frame, Image.Image):
            arr = np.array(frame.convert("RGB"))
        else:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)

        qid = f"EDGE-{uuid.uuid4().hex[:8].upper()}"
        ts = datetime.now(timezone.utc).isoformat()
        img_path = self.captures_dir / f"{qid}_{patient_id}.png"
        cv2.imwrite(str(img_path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))

        qc_status = "PASS" if qc_passed else "NEEDS_RETAKE"
        sync_status = "QUEUED_OFFLINE" if offline_mode else "SYNCED"
        synced_at = None if offline_mode else ts

        case = QueuedScreeningCase(
            queue_id=qid,
            patient_id=patient_id,
            eye=eye,
            captured_at=ts,
            image_path=str(img_path),
            qc_status=qc_status,
            clarity_score=round(float(clarity_score), 3),
            retake_guidance=retake_guidance,
            sync_status=sync_status,
            synced_at=synced_at,
            notes=notes,
        )
        self.cases.append(case)
        self._save()
        return case

    def get_pending_cases(self) -> List[QueuedScreeningCase]:
        return [c for c in self.cases if c.sync_status == "QUEUED_OFFLINE"]

    def sync_pending(
        self,
        sync_callback: Optional[Callable[[QueuedScreeningCase], bool]] = None,
    ) -> Dict[str, Any]:
        """Synchronizes all pending offline captures once connectivity returns."""
        pending = self.get_pending_cases()
        synced_ids: List[str] = []
        failed_ids: List[str] = []
        now_ts = datetime.now(timezone.utc).isoformat()

        for case in pending:
            ok = True
            if sync_callback is not None:
                try:
                    ok = bool(sync_callback(case))
                except Exception:
                    ok = False
            if ok:
                case.sync_status = "SYNCED"
                case.synced_at = now_ts
                synced_ids.append(case.queue_id)
            else:
                failed_ids.append(case.queue_id)

        self._save()
        return {
            "attempted": len(pending),
            "synced_count": len(synced_ids),
            "failed_count": len(failed_ids),
            "synced_ids": synced_ids,
            "remaining_offline": len(self.get_pending_cases()),
        }

    def get_latest_synced_or_pending_image(self) -> Optional[Image.Image]:
        if not self.cases:
            return None
        latest = self.cases[-1]
        p = Path(latest.image_path)
        if p.exists():
            return Image.open(p).convert("RGB")
        return None

    def format_queue_markdown(self) -> str:
        pending = len(self.get_pending_cases())
        total = len(self.cases)
        if total == 0:
            return "*Edge Screening Queue is empty. Capture or queue a fundus frame to store offline.*"

        lines = [
            f"### Edge Screening Queue ({pending} Pending Offline / {total} Total)",
            "",
            "| Queue ID | Patient | Eye | QC Status | Clarity | Sync State | Guidance |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for c in reversed(self.cases[-8:]):
            sync_badge = "🟡 QUEUED_OFFLINE" if c.sync_status == "QUEUED_OFFLINE" else "🟢 SYNCED"
            qc_badge = "🟢 PASS" if c.qc_status == "PASS" else "🟠 NEEDS_RETAKE"
            lines.append(
                f"| `{c.queue_id}` | `{c.patient_id}` | {c.eye} | {qc_badge} | `{c.clarity_score*100:.0f}%` | {sync_badge} | {c.retake_guidance[:48]} |"
            )
        return "\n".join(lines)

    def clear_queue(self) -> None:
        self.cases = []
        self._save()
