"""背後からの覗き見（後ろ姿・マスク・見切れ等）を検知する人体検出モジュール。

torchvision の Faster R-CNN MobileNetV3-Large FPN (COCO) を使用し、
追加パッケージなしで高精度な人体 (class=1) カウントを行う。
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
from typing import Any, Callable, Protocol, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

COCO_PERSON_CLASS_ID = 1


@dataclass(frozen=True)
class DetectedPerson:
    """検出された人体領域。"""

    bbox: tuple[float, float, float, float]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": self.bbox,
            "score": self.score,
        }


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _overlap_metrics(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float]:
    """2つのボックスの (IoU, IoS=小さい方の面積に対する重なり割合) を返す。"""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = _box_area(a)
    area_b = _box_area(b)
    union = area_a + area_b - inter
    min_area = min(area_a, area_b)
    iou = inter / union if union > 0.0 else 0.0
    ios = inter / min_area if min_area > 0.0 else 0.0
    return iou, ios


def deduplicate_person_boxes(
    persons: Sequence[DetectedPerson],
    iou_threshold: float = 0.35,
    ios_threshold: float = 0.50,
) -> list[DetectedPerson]:
    """同一人物に対する重複・入れ子検出（全身＋上半身／腕など）を高信頼度側へ統合する。"""
    ordered = sorted(persons, key=lambda p: p.score, reverse=True)
    kept: list[DetectedPerson] = []
    for candidate in ordered:
        is_duplicate = False
        for existing in kept:
            iou, ios = _overlap_metrics(candidate.bbox, existing.bbox)
            if iou >= iou_threshold or ios >= ios_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(candidate)
    return kept


class PersonDetectorProtocol(Protocol):
    def detect(
        self,
        frame_bgr: np.ndarray,
        min_score: float = 0.85,
        min_area_ratio: float = 0.05,
    ) -> list[DetectedPerson]:
        ...


class TorchvisionPersonDetector:
    """torchvision Faster R-CNN による人体検出器（重複・入れ子マージ対応）。"""

    def __init__(self, model: Any, device: Any, use_fp16: bool = True, max_side: int = 640) -> None:
        self._model = model
        self._device = device
        self._use_fp16 = bool(use_fp16) and getattr(device, "type", "cpu") == "cuda"
        self._max_side = max(160, int(max_side))
        self._lock = threading.Lock()

    def detect(
        self,
        frame_bgr: np.ndarray,
        min_score: float = 0.85,
        min_area_ratio: float = 0.05,
    ) -> list[DetectedPerson]:
        import torch

        orig_h, orig_w = frame_bgr.shape[:2]
        if orig_h <= 0 or orig_w <= 0:
            return []

        scale = 1.0
        longest = max(orig_h, orig_w)
        if longest > self._max_side:
            scale = self._max_side / float(longest)
            resized = cv2.resize(
                frame_bgr,
                (max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = frame_bgr

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div_(255.0).to(self._device)

        with self._lock, torch.inference_mode():
            if self._use_fp16:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = self._model([tensor])
            else:
                outputs = self._model([tensor])

        if not outputs:
            return []

        out = outputs[0]
        boxes = out["boxes"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()

        frame_area = float(orig_h * orig_w)
        inv_scale = 1.0 / scale
        persons: list[DetectedPerson] = []
        for box, label, score in zip(boxes, labels, scores):
            if int(label) != COCO_PERSON_CLASS_ID:
                continue
            sc = float(score)
            if sc < min_score:
                continue
            x1 = max(0.0, min(float(orig_w), float(box[0]) * inv_scale))
            y1 = max(0.0, min(float(orig_h), float(box[1]) * inv_scale))
            x2 = max(0.0, min(float(orig_w), float(box[2]) * inv_scale))
            y2 = max(0.0, min(float(orig_h), float(box[3]) * inv_scale))
            area_ratio = (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / frame_area
            if area_ratio < min_area_ratio:
                continue
            persons.append(DetectedPerson(bbox=(x1, y1, x2, y2), score=sc))

        return deduplicate_person_boxes(persons)


def load_person_detector(
    model_name: str = "fasterrcnn_resnet50_fpn_v2",
    use_fp16: bool = True,
    status_callback: Callable[[str], None] | None = None,
) -> TorchvisionPersonDetector:
    """高精度な人体検出モデル (Faster R-CNN ResNet50-FPN v2 / MobileNetV3-FPN) を読み込む。"""
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
        fasterrcnn_resnet50_fpn_v2,
    )

    def notify(msg: str) -> None:
        logger.info(msg)
        if status_callback:
            status_callback(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = (model_name or "fasterrcnn_resnet50_fpn_v2").strip().lower()
    if name == "fasterrcnn_mobilenet_v3":
        notify(f"人体検出モデル (Faster R-CNN MobileNetV3-FPN, device={device}) を読み込み中...")
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT)
    else:
        notify(f"人体検出モデル (Faster R-CNN ResNet50-FPN v2, device={device}) を読み込み中...")
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)

    model.eval()
    model.to(device)
    notify("人体検出モデルの読み込みが完了しました。")
    return TorchvisionPersonDetector(model=model, device=device, use_fp16=use_fp16)
