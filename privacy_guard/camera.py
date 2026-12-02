"""バックグラウンドスレッドでカメラ映像の取得・顔認識・自動再接続を行うワーカー。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import logging
import platform
import threading
import time
from typing import Callable

import cv2
import numpy as np

from .config import AppConfig
from .detector_state import AlertStateMachine, AlertStateSnapshot, EvaluationInput
from .image_io import save_intruder_snapshot
from .liveness import LivenessChecker
from .person_detector import DetectedPerson, PersonDetectorProtocol
from .preprocess import enhance_low_light_frame
from .recognizer import DetectedFace, FaceRecognizer

logger = logging.getLogger(__name__)


@dataclass
class MonitorSnapshot:
    """UIスレッドが安全に参照するための監視状態スナップショット。"""

    frame: np.ndarray | None = None
    faces: list[DetectedFace] = field(default_factory=list)
    persons: list[DetectedPerson] = field(default_factory=list)
    alert_state: AlertStateSnapshot = field(
        default_factory=lambda: AlertStateSnapshot(
            alert_active=False,
            paused=False,
            pause_remaining_seconds=0.0,
            reason="",
            reason_ascii="",
            consecutive_alert_hits=0,
        )
    )
    camera_connected: bool = False
    fps: float = 0.0
    last_similarity: float | None = None
    owner_count: int = 0
    saved_alert_count: int = 0
    status_message: str = "初期化中..."


def default_camera_opener(camera_index: int) -> cv2.VideoCapture:
    """Windows環境ではDirectShowを優先し、失敗時にデフォルトバックエンドへフォールバックする。"""
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


class CameraMonitorWorker:
    """カメラ読み取りとAI推論を非同期スレッドで実行するクラス。"""

    def __init__(
        self,
        config: AppConfig,
        recognizer: FaceRecognizer,
        base_dir: str,
        camera_opener: Callable[[int], cv2.VideoCapture] | None = None,
        person_detector: PersonDetectorProtocol | None = None,
    ) -> None:
        self._config = config
        self._recognizer = recognizer
        self._person_detector = person_detector
        self._base_dir = base_dir
        self._camera_opener = camera_opener or default_camera_opener

        self._state_machine = AlertStateMachine(
            confirm_frames=config.alert_confirm_frames,
            hold_seconds=config.alert_hold_seconds,
        )
        self._liveness_checker = LivenessChecker()
        self._person_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="PersonDet")

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_faces: list[DetectedFace] = []
        self._latest_persons: list[DetectedPerson] = []
        self._camera_connected: bool = False
        self._fps: float = 0.0
        self._last_similarity: float | None = None
        self._saved_alert_count: int = 0
        self._status_message: str = "起動中..."
        self._last_save_monotonic: float = float("-inf")
        self._last_owner_seen_monotonic: float = float("-inf")
        self._last_owner_bbox: tuple[float, float, float, float] | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="CameraMonitorWorker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        self._person_executor.shutdown(wait=False)

    def update_config(
        self,
        similarity_threshold: float | None = None,
        alert_confirm_frames: int | None = None,
        alert_hold_seconds: float | None = None,
        min_det_score: float | None = None,
        enable_person_detection: bool | None = None,
    ) -> None:
        with self._lock:
            if similarity_threshold is not None:
                self._config.similarity_threshold = similarity_threshold
            if alert_confirm_frames is not None:
                self._config.alert_confirm_frames = alert_confirm_frames
            if alert_hold_seconds is not None:
                self._config.alert_hold_seconds = alert_hold_seconds
            if min_det_score is not None:
                self._config.min_det_score = min_det_score
            if enable_person_detection is not None:
                self._config.enable_person_detection = bool(enable_person_detection)
                if not self._config.enable_person_detection:
                    self._latest_persons = []
            self._config.validate()
            self._state_machine.update_parameters(
                confirm_frames=self._config.alert_confirm_frames,
                hold_seconds=self._config.alert_hold_seconds,
            )

    def get_validated_settings(self) -> tuple[float, int, float]:
        with self._lock:
            return (
                self._config.similarity_threshold,
                self._config.alert_confirm_frames,
                self._config.alert_hold_seconds,
            )

    def save_config(self, path: str, show_preview_on_start: bool | None = None) -> AppConfig:
        """現在の設定をスレッドセーフにコピー・検証してディスクへ保存する。"""
        with self._lock:
            if show_preview_on_start is not None:
                self._config.show_preview_on_start = bool(show_preview_on_start)
            self._config.validate()
            snapshot_cfg = AppConfig(**asdict(self._config))
        snapshot_cfg.save(path)
        return snapshot_cfg

    def set_manual_pause(self, paused: bool) -> None:
        with self._lock:
            self._state_machine.set_manual_pause(paused)

    def pause_for(self, seconds: float) -> None:
        with self._lock:
            self._state_machine.pause_for(seconds)

    def resume(self) -> None:
        with self._lock:
            self._state_machine.resume()

    def register_current_frame_as_owner(self) -> tuple[bool, str]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
            min_det = self._config.min_det_score
            owner_dir = self._config.resolve_path(self._base_dir, self._config.owner_faces_dir)
            cache_path = self._config.resolve_path(self._base_dir, self._config.cache_file)

        if frame is None:
            return False, "カメラ映像が取得できていません。"

        return self._recognizer.register_face_from_frame(
            frame=frame,
            owner_dir=owner_dir,
            cache_path=cache_path,
            min_det_score=min_det,
        )

    def get_snapshot(self, include_frame: bool = False) -> MonitorSnapshot:
        with self._lock:
            alert_state = self._state_machine.tick()
            return MonitorSnapshot(
                frame=self._latest_frame.copy() if (include_frame and self._latest_frame is not None) else None,
                faces=list(self._latest_faces),
                persons=list(self._latest_persons),
                alert_state=alert_state,
                camera_connected=self._camera_connected,
                fps=self._fps,
                last_similarity=self._last_similarity,
                owner_count=self._recognizer.owner_count,
                saved_alert_count=self._saved_alert_count,
                status_message=self._status_message,
            )

    def _run_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        frame_count = 0
        consecutive_read_failures = 0
        fps_window_start = time.monotonic()
        fps_frame_counter = 0

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    with self._lock:
                        self._camera_connected = False
                        self._status_message = f"カメラ #{self._config.camera_index} に接続中..."
                        cam_idx = self._config.camera_index
                        reconnect_wait = self._config.camera_reconnect_interval

                    cap = self._camera_opener(cam_idx)
                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            cap.release()
                            cap = None
                        with self._lock:
                            self._status_message = f"カメラ #{cam_idx} を開けません。再接続を待機中..."
                        self._stop_event.wait(reconnect_wait)
                        continue

                    consecutive_read_failures = 0
                    with self._lock:
                        self._camera_connected = True
                        self._status_message = "監視中"

                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 15:
                        logger.warning("カメラフレーム取得が連続失敗したため再接続します。")
                        cap.release()
                        cap = None
                        with self._lock:
                            self._camera_connected = False
                            self._latest_faces = []
                            self._latest_persons = []
                            self._state_machine.reset_alert()
                            self._liveness_checker.reset()
                            self._last_owner_bbox = None
                            self._status_message = "カメラ接続が切れました。再接続中..."
                    else:
                        self._stop_event.wait(0.05)
                    continue

                consecutive_read_failures = 0
                frame_count += 1
                fps_frame_counter += 1

                now_mono = time.monotonic()
                elapsed_fps = now_mono - fps_window_start
                if elapsed_fps >= 1.0:
                    current_fps = fps_frame_counter / elapsed_fps
                    fps_window_start = now_mono
                    fps_frame_counter = 0
                    with self._lock:
                        self._fps = current_fps

                with self._lock:
                    self._latest_frame = frame
                    every_n = self._config.process_every_n_frames
                    sim_th = self._config.similarity_threshold
                    min_det = self._config.min_det_score
                    min_px = self._config.min_face_size_px
                    match_top_k = self._config.match_top_k
                    enable_person_det = self._config.enable_person_detection
                    person_score = self._config.person_det_score
                    min_person_area = self._config.min_person_area_ratio
                    enable_low_light = self._config.enable_low_light_enhancement
                    enable_liveness = self._config.enable_liveness_check
                    continuity_sec = self._config.owner_continuity_seconds
                    continuity_margin = self._config.owner_continuity_margin
                    paused = self._state_machine.is_paused(now_mono)
                    save_cooldown = self._config.save_cooldown_seconds
                    max_logs = self._config.max_intruder_logs
                    annotate = self._config.save_annotated_log
                    save_dir = self._config.resolve_path(self._base_dir, self._config.intruder_save_dir)

                if paused:
                    with self._lock:
                        self._state_machine.tick(now_mono)
                        self._latest_faces = []
                        self._latest_persons = []
                        self._liveness_checker.reset()
                        self._last_owner_bbox = None
                    self._stop_event.wait(0.03)
                    continue

                if frame_count % every_n == 0:
                    proc_frame = frame
                    if enable_low_light:
                        proc_frame, _ = enhance_low_light_frame(frame)

                    person_future = None
                    if enable_person_det and self._person_detector is not None:
                        person_future = self._person_executor.submit(
                            self._person_detector.detect,
                            proc_frame,
                            person_score,
                            min_person_area,
                        )

                    try:
                        detected, evaluation = self._recognizer.analyze_frame(
                            frame=proc_frame,
                            similarity_threshold=sim_th,
                            min_det_score=min_det,
                            min_face_size_px=min_px,
                            match_top_k=match_top_k,
                            person_count=0,
                        )
                    except Exception as exc:
                        logger.exception("顔認識処理中にエラーが発生しました: %s", exc)
                        if person_future is not None:
                            person_future.cancel()
                        self._stop_event.wait(0.1)
                        continue

                    detected_persons: list[DetectedPerson] = []
                    if person_future is not None:
                        try:
                            detected_persons = person_future.result(timeout=5.0)
                        except Exception as exc:
                            logger.exception("人体検出処理中にエラーが発生しました: %s", exc)

                    person_count = len(detected_persons)
                    if person_count > 1:
                        if evaluation.has_intruder:
                            people = max(evaluation.face_count, person_count)
                            sim_txt = f"{evaluation.min_similarity:.2f}" if evaluation.min_similarity is not None else "0.00"
                            evaluation = EvaluationInput(
                                face_count=evaluation.face_count,
                                has_intruder=True,
                                person_count=person_count,
                                reason=f"複数人・未登録の人物を検知 ({people}人 / 類似度 {sim_txt})",
                                reason_ascii=f"MULTI+UNKNOWN ({people} people, sim={sim_txt})",
                                min_similarity=evaluation.min_similarity,
                            )
                        elif evaluation.face_count <= 1:
                            evaluation = EvaluationInput(
                                face_count=evaluation.face_count,
                                has_intruder=evaluation.has_intruder,
                                person_count=person_count,
                                reason=f"背後・複数人を検知 (人体 {person_count}人)",
                                reason_ascii=f"MULTIPLE PERSONS ({person_count})",
                                min_similarity=evaluation.min_similarity,
                            )

                    # オーナー連続性ガード: 直前までほぼ同じ位置にオーナーが単独でいた場合、
                    # 一時的な下向き・頬杖でのわずかな類似度低下による誤警報を抑える
                    if (
                        len(detected) == 1
                        and person_count <= 1
                        and continuity_sec > 0.0
                        and continuity_margin > 0.0
                    ):
                        f0 = detected[0]
                        if f0.is_owner:
                            self._last_owner_seen_monotonic = now_mono
                            self._last_owner_bbox = f0.bbox
                        elif (
                            self._last_owner_bbox is not None
                            and (now_mono - self._last_owner_seen_monotonic) <= continuity_sec
                        ):
                            relaxed_th = max(0.18, sim_th - continuity_margin)
                            px1, py1, px2, py2 = self._last_owner_bbox
                            cx1, cy1, cx2, cy2 = f0.bbox
                            prev_cx, prev_cy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                            cur_cx, cur_cy = (cx1 + cx2) * 0.5, (cy1 + cy2) * 0.5
                            ref_size = max(1.0, max(px2 - px1, py2 - py1))
                            dist = float(((cur_cx - prev_cx) ** 2 + (cur_cy - prev_cy) ** 2) ** 0.5)
                            if dist <= ref_size * 0.85 and f0.similarity >= relaxed_th:
                                detected = [
                                    DetectedFace(
                                        bbox=f0.bbox,
                                        det_score=f0.det_score,
                                        similarity=f0.similarity,
                                        is_owner=True,
                                        embedding=f0.embedding,
                                    )
                                ]
                                evaluation = EvaluationInput(
                                    face_count=1,
                                    has_intruder=False,
                                    person_count=person_count,
                                    reason="",
                                    reason_ascii="",
                                    min_similarity=f0.similarity,
                                )
                                self._last_owner_bbox = f0.bbox
                    elif len(detected) == 0:
                        if (now_mono - self._last_owner_seen_monotonic) > continuity_sec:
                            self._last_owner_bbox = None
                    else:
                        self._last_owner_bbox = None

                    # オーナー1人のみ映っている場合、写真・静止画によるなりすましを検査
                    if enable_liveness and len(detected) == 1 and not evaluation.has_intruder and person_count <= 1:
                        liveness = self._liveness_checker.evaluate(frame, detected[0].bbox)
                        if not liveness.is_live:
                            evaluation = EvaluationInput(
                                face_count=evaluation.face_count,
                                has_intruder=True,
                                person_count=person_count,
                                reason=liveness.reason,
                                reason_ascii=liveness.reason_ascii,
                                min_similarity=evaluation.min_similarity,
                            )
                    elif len(detected) != 1:
                        self._liveness_checker.reset()

                    with self._lock:
                        state = self._state_machine.update(evaluation, now=now_mono)
                        self._latest_faces = detected
                        self._latest_persons = detected_persons
                        if detected:
                            self._last_similarity = evaluation.min_similarity

                    if (
                        state.alert_active
                        and state.consecutive_alert_hits > 0
                        and (now_mono - self._last_save_monotonic >= save_cooldown)
                    ):
                        saved = save_intruder_snapshot(
                            save_dir=save_dir,
                            frame=frame,
                            faces_info=[f.to_dict() for f in detected],
                            persons_info=[p.to_dict() for p in detected_persons],
                            reason=state.reason or evaluation.reason,
                            reason_ascii=state.reason_ascii or evaluation.reason_ascii,
                            max_logs=max_logs,
                            annotate=annotate,
                        )
                        if saved:
                            self._last_save_monotonic = now_mono
                            with self._lock:
                                self._saved_alert_count += 1
                            logger.warning("警報検知＆保存: %s -> %s", state.reason, saved)
                else:
                    with self._lock:
                        self._state_machine.tick(now_mono)
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._camera_connected = False
