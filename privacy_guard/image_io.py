"""日本語/Unicodeパスに対応した画像入出力および侵入者ログ管理モジュール。"""

from __future__ import annotations

import csv
import datetime
import logging
import os
from typing import Iterable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
EVENTS_CSV_FILENAME = "events.csv"


def imread_unicode(path: str) -> np.ndarray | None:
    """日本語などの非ASCII文字を含むパスでも安全に画像を読み込む。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning("画像の読み込みに失敗しました (%s): %s", path, exc)
        return None


def imwrite_unicode(path: str, image: np.ndarray, jpg_quality: int = 90) -> bool:
    """日本語などの非ASCII文字を含むパスでも安全に画像を書き出す。"""
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        ext = os.path.splitext(path)[1].lower() or ".jpg"
        params: list[int] = []
        if ext in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]
        ok, encoded = cv2.imencode(ext, image, params)
        if not ok:
            return False
        encoded.tofile(path)
        return True
    except Exception as exc:
        logger.warning("画像の保存に失敗しました (%s): %s", path, exc)
        return False


def list_image_files(directory: str) -> list[str]:
    """指定ディレクトリ直下の対応画像ファイルパス一覧をソートして返す。"""
    if not os.path.isdir(directory):
        return []
    result: list[str] = []
    for entry in os.scandir(directory):
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        if ext in SUPPORTED_IMAGE_EXTENSIONS:
            result.append(entry.path)
    result.sort()
    return result


def annotate_frame(
    frame: np.ndarray,
    faces_info: Sequence[dict],
    reason: str = "",
    timestamp_text: str | None = None,
    persons_info: Sequence[dict] | None = None,
) -> np.ndarray:
    """人体枠・顔枠・類似度・タイムスタンプを描画したフレームコピーを返す。"""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    if persons_info:
        for pinfo in persons_info:
            bbox = pinfo.get("bbox")
            if bbox is None or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            score = float(pinfo.get("score", 0.0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                annotated,
                f"PERSON {score:.2f}",
                (x1 + 4, max(44, y1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                1,
                cv2.LINE_AA,
            )

    for info in faces_info:
        bbox = info.get("bbox")
        if bbox is None or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        is_owner = bool(info.get("is_owner", False))
        sim = float(info.get("similarity", 0.0))

        color = (46, 204, 113) if is_owner else (0, 0, 235)  # BGR: 緑=オーナー, 赤=他人
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{'OWNER' if is_owner else 'UNKNOWN'} {sim:.2f}"
        text_y = max(20, y1 - 8)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    ts = timestamp_text or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header = f"{ts}" + (f" | {reason}" if reason else "")
    cv2.rectangle(annotated, (0, 0), (w, 30), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        header,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def rotate_intruder_logs(save_dir: str, max_logs: int) -> int:
    """古い侵入者ログ画像を削除し、最大件数以内に保つ。削除した件数を返す。"""
    if max_logs <= 0 or not os.path.isdir(save_dir):
        return 0

    candidates: list[tuple[float, str]] = []
    for entry in os.scandir(save_dir):
        if not entry.is_file():
            continue
        name_lower = entry.name.lower()
        if not name_lower.startswith("intruder_"):
            continue
        ext = os.path.splitext(name_lower)[1]
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, entry.path))

    excess = len(candidates) - max_logs
    if excess <= 0:
        return 0

    candidates.sort(key=lambda item: (item[0], item[1]))
    deleted = 0
    for _, path in candidates[:excess]:
        try:
            os.remove(path)
            deleted += 1
        except OSError as exc:
            logger.warning("古いログの削除に失敗しました (%s): %s", path, exc)
    return deleted


def append_event_csv(
    save_dir: str,
    timestamp: datetime.datetime,
    reason: str,
    face_count: int,
    min_similarity: float | None,
    saved_filename: str,
) -> None:
    """検知イベントをCSVログへ追記する（Excel対応UTF-8 BOM付き）。"""
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, EVENTS_CSV_FILENAME)
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    try:
        with open(csv_path, "a", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "reason", "face_count", "min_similarity", "image_file"])
            sim_str = f"{min_similarity:.4f}" if min_similarity is not None else ""
            writer.writerow([
                timestamp.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                reason,
                face_count,
                sim_str,
                saved_filename,
            ])
    except OSError as exc:
        logger.warning("イベントCSVの書き込みに失敗しました (%s): %s", csv_path, exc)


def save_intruder_snapshot(
    save_dir: str,
    frame: np.ndarray,
    faces_info: Sequence[dict],
    reason: str,
    reason_ascii: str,
    max_logs: int = 200,
    annotate: bool = True,
    now: datetime.datetime | None = None,
    persons_info: Sequence[dict] | None = None,
) -> str | None:
    """侵入者フレームを保存し、イベントCSV追記とローテーションを実行する。"""
    os.makedirs(save_dir, exist_ok=True)
    ts = now or datetime.datetime.now()
    filename = f"intruder_{ts.strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
    save_path = os.path.join(save_dir, filename)

    image_to_save = (
        annotate_frame(
            frame,
            faces_info,
            reason=reason_ascii,
            timestamp_text=ts.strftime("%Y-%m-%d %H:%M:%S"),
            persons_info=persons_info,
        )
        if annotate
        else frame
    )
    if not imwrite_unicode(save_path, image_to_save):
        return None

    sims = [float(f["similarity"]) for f in faces_info if "similarity" in f]
    min_sim = min(sims) if sims else None
    append_event_csv(save_dir, ts, reason, len(faces_info), min_sim, filename)
    rotate_intruder_logs(save_dir, max_logs)
    return save_path
