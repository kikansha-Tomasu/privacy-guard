from dataclasses import dataclass
import os
import tempfile
import time
import unittest

import numpy as np

from privacy_guard.camera import CameraMonitorWorker
from privacy_guard.config import AppConfig
from privacy_guard.recognizer import FaceRecognizer


@dataclass
class FakeFace:
    bbox: tuple[float, float, float, float]
    normed_embedding: np.ndarray
    det_score: float = 0.95


class FakeVideoCapture:
    def __init__(self, fail_first_n: int = 0) -> None:
        self._opened = True
        self._fail_remaining = fail_first_n
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self):
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            return False, None
        time.sleep(0.01)
        return True, np.zeros((120, 160, 3), dtype=np.uint8)

    def release(self) -> None:
        self._opened = False
        self.released = True


class FakeIntruderEngine:
    def get(self, _img: np.ndarray):
        return [
            FakeFace(
                bbox=(10, 10, 90, 90),
                normed_embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
                det_score=0.95,
            )
        ]


class TestCameraMonitorWorker(unittest.TestCase):
    def test_worker_triggers_alert_and_saves_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                process_every_n_frames=1,
                alert_confirm_frames=2,
                alert_hold_seconds=1.0,
                save_cooldown_seconds=0.5,
            ).validate()
            rec = FaceRecognizer(engine=FakeIntruderEngine())
            rec._owner_matrix = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

            cap = FakeVideoCapture()
            worker = CameraMonitorWorker(
                config=cfg,
                recognizer=rec,
                base_dir=tmp,
                camera_opener=lambda _idx: cap,
            )
            worker.start()
            try:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    snap = worker.get_snapshot(include_frame=True)
                    if snap.alert_state.alert_active and snap.saved_alert_count >= 1:
                        break
                    time.sleep(0.05)

                snap = worker.get_snapshot(include_frame=True)
                self.assertTrue(snap.camera_connected)
                self.assertTrue(snap.alert_state.alert_active)
                self.assertGreaterEqual(snap.saved_alert_count, 1)
                self.assertIsNotNone(snap.frame)

                # 一時停止で即座に警戒が解除されること
                worker.set_manual_pause(True)
                snap_paused = worker.get_snapshot()
                self.assertTrue(snap_paused.alert_state.paused)
                self.assertFalse(snap_paused.alert_state.alert_active)
            finally:
                worker.stop(timeout=3.0)
                self.assertTrue(cap.released)

    def test_worker_reconnects_after_read_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                process_every_n_frames=1,
                camera_reconnect_interval=0.1,
            ).validate()
            rec = FaceRecognizer(engine=FakeIntruderEngine())
            rec._owner_matrix = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

            open_count = 0

            def opener(_idx: int):
                nonlocal open_count
                open_count += 1
                # 1回目のカメラは20回連続失敗し再接続を誘発、2回目は正常動作
                return FakeVideoCapture(fail_first_n=20 if open_count == 1 else 0)

            worker = CameraMonitorWorker(
                config=cfg,
                recognizer=rec,
                base_dir=tmp,
                camera_opener=opener,
            )
            worker.start()
            try:
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline:
                    if open_count >= 2 and worker.get_snapshot().camera_connected:
                        break
                    time.sleep(0.05)
                self.assertGreaterEqual(open_count, 2)
                self.assertTrue(worker.get_snapshot().camera_connected)
            finally:
                worker.stop(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
