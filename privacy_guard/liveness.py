"""写真・スマホ画面によるなりすまし突破を検知する軽量ライブネス（生体）判定モジュール。

誤警報を極力抑えるため、以下の複数指標を組み合わせて保守的に判定する：
1. 顔領域のテクスチャ鮮鋭度・色分散（極端に平坦な印刷物・白飛びスマホ画面を検出）
2. 時間的フレーム差分（複数フレーム連続で画素変化がほぼゼロの静止画攻撃を検出）
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class LivenessResult:
    """ライブネス判定結果。"""

    is_live: bool
    score: float  # 0.0 (偽装疑い) 〜 1.0 (生体)
    reason: str = ""
    reason_ascii: str = ""


class LivenessChecker:
    """単一フレームのテクスチャ解析＋連続フレームの微小運動解析によるライブネス判定器。"""

    def __init__(
        self,
        history_size: int = 12,
        static_diff_threshold: float = 0.25,
        min_static_frames: int = 10,
        min_laplacian_var: float = 10.0,
        min_chroma_std: float = 3.5,
    ) -> None:
        self._history_size = max(2, int(history_size))
        self._static_diff_threshold = max(0.0, float(static_diff_threshold))
        self._min_static_frames = max(2, int(min_static_frames))
        self._min_laplacian_var = max(0.0, float(min_laplacian_var))
        self._min_chroma_std = max(0.0, float(min_chroma_std))

        self._prev_crop_gray: np.ndarray | None = None
        self._motion_history: deque[float] = deque(maxlen=self._history_size)

    def reset(self) -> None:
        self._prev_crop_gray = None
        self._motion_history.clear()

    @staticmethod
    def _extract_face_roi(frame_bgr: np.ndarray, bbox: Sequence[float]) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w, x2))
        y2 = max(0, min(h, y2))
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return None
        return frame_bgr[y1:y2, x1:x2]

    def evaluate(self, frame_bgr: np.ndarray, bbox: Sequence[float]) -> LivenessResult:
        """オーナーと一致した顔領域が生体（実人物）かを判定する。"""
        roi = self._extract_face_roi(frame_bgr, bbox)
        if roi is None:
            return LivenessResult(is_live=True, score=1.0)

        resized = cv2.resize(roi, (96, 96), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # 1. テクスチャ鮮鋭度（印刷物・ピンボケ写真・画面モアレの検出）
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        tex_score = min(1.0, lap_var / max(1.0, self._min_laplacian_var * 3.0))

        # 2. 色差標準偏差（モノクロ印刷や白飛び液晶の検出）
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        chroma_std = 0.5 * (float(np.std(ycrcb[:, :, 1])) + float(np.std(ycrcb[:, :, 2])))
        chroma_score = min(1.0, chroma_std / max(1.0, self._min_chroma_std * 2.5))

        # 3. 連続フレーム間の微小運動（完全静止した写真攻撃の検出）
        motion_val = None
        if self._prev_crop_gray is not None:
            diff = cv2.absdiff(gray, self._prev_crop_gray)
            motion_val = float(np.mean(diff))
            self._motion_history.append(motion_val)
        self._prev_crop_gray = gray

        is_completely_static = (
            len(self._motion_history) >= self._min_static_frames
            and all(m < self._static_diff_threshold for m in list(self._motion_history)[-self._min_static_frames :])
        )

        motion_score = 0.0 if is_completely_static else 1.0
        combined_score = round(0.45 * tex_score + 0.20 * chroma_score + 0.35 * motion_score, 3)

        if is_completely_static:
            return LivenessResult(
                is_live=False,
                score=combined_score,
                reason="静止画によるなりすましの疑い（動きなし）",
                reason_ascii="SPOOF SUSPECTED (STATIC IMAGE)",
            )

        if lap_var < self._min_laplacian_var and chroma_std < self._min_chroma_std:
            return LivenessResult(
                is_live=False,
                score=combined_score,
                reason="写真・画面によるなりすましの疑い（低テクスチャ）",
                reason_ascii="SPOOF SUSPECTED (FLAT TEXTURE)",
            )

        return LivenessResult(is_live=True, score=combined_score)
