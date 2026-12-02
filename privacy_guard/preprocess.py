"""暗所・逆光環境での顔検出・認識精度を高める適応的前処理モジュール。"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_low_light_frame(
    frame_bgr: np.ndarray,
    dark_luma_threshold: float = 70.0,
    low_contrast_threshold: float = 22.0,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> tuple[np.ndarray, bool]:
    """暗所または低コントラスト時のみ YCrCb の輝度チャンネルへ穏やかな CLAHE を適用する。

    通常照度のフレームは一切変更せずそのまま返す（画質劣化・オーバーヘッドゼロ）。
    Returns:
        (processed_frame, was_enhanced)
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, False

    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y_channel = ycrcb[:, :, 0]
    mean_luma = float(np.mean(y_channel))
    std_luma = float(np.std(y_channel))

    if mean_luma >= dark_luma_threshold and std_luma >= low_contrast_threshold:
        return frame_bgr, False

    # 暗さに応じてクリップリミットを控えめに調整（ノイズ増幅を防ぐ）
    effective_clip = min(3.0, max(1.2, float(clip_limit)))
    clahe = cv2.createCLAHE(clipLimit=effective_clip, tileGridSize=tile_grid_size)
    ycrcb[:, :, 0] = clahe.apply(y_channel)
    enhanced = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return enhanced, True
