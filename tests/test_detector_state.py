import unittest

from privacy_guard.detector_state import AlertStateMachine, EvaluationInput


class TestAlertStateMachine(unittest.TestCase):
    def test_debounce_requires_consecutive_hits(self) -> None:
        sm = AlertStateMachine(confirm_frames=2, hold_seconds=1.5)
        threat = EvaluationInput(face_count=1, has_intruder=True, reason="他人検知", reason_ascii="UNKNOWN")
        safe = EvaluationInput(face_count=1, has_intruder=False)

        # 1回目の単発誤検知では発動しない
        s1 = sm.update(threat, now=10.0)
        self.assertFalse(s1.alert_active)
        self.assertEqual(s1.consecutive_alert_hits, 1)

        # 安全に戻ればカウントがリセットされる
        s2 = sm.update(safe, now=10.2)
        self.assertFalse(s2.alert_active)
        self.assertEqual(s2.consecutive_alert_hits, 0)

        # 2回連続で発動する
        self.assertFalse(sm.update(threat, now=11.0).alert_active)
        s4 = sm.update(threat, now=11.1)
        self.assertTrue(s4.alert_active)
        self.assertEqual(s4.reason, "他人検知")

    def test_hold_seconds_prevents_flicker(self) -> None:
        sm = AlertStateMachine(confirm_frames=1, hold_seconds=2.0)
        threat = EvaluationInput(face_count=2, has_intruder=False, reason="複数人検知")
        safe = EvaluationInput(face_count=1, has_intruder=False)

        self.assertTrue(sm.update(threat, now=100.0).alert_active)

        # 1秒後に安全になってもホールド中なので維持される
        self.assertTrue(sm.update(safe, now=101.0).alert_active)

        # tick() で2秒経過後に解除される
        self.assertFalse(sm.tick(now=102.0).alert_active)

    def test_manual_and_timed_pause(self) -> None:
        sm = AlertStateMachine(confirm_frames=1, hold_seconds=2.0)
        threat = EvaluationInput(face_count=1, has_intruder=True, reason="他人")

        self.assertTrue(sm.update(threat, now=10.0).alert_active)

        # 手動一時停止で即解除
        sm.set_manual_pause(True)
        snap = sm.update(threat, now=10.5)
        self.assertTrue(snap.paused)
        self.assertFalse(snap.alert_active)

        # 再開後は再び検知する
        sm.resume()
        self.assertTrue(sm.update(threat, now=11.0).alert_active)

        # 30秒時限一時停止
        sm.pause_for(30.0, now=20.0)
        snap_p = sm.update(threat, now=35.0)
        self.assertTrue(snap_p.paused)
        self.assertFalse(snap_p.alert_active)
        self.assertAlmostEqual(snap_p.pause_remaining_seconds, 15.0)

        # 30秒経過後は自動で監視復帰
        snap_after = sm.update(threat, now=50.1)
        self.assertFalse(snap_after.paused)
        self.assertTrue(snap_after.alert_active)

        # reset_alert でカメラ切断時に残留警戒がクリアされること
        sm.reset_alert()
        snap_reset = sm.snapshot(now=50.2)
        self.assertFalse(snap_reset.alert_active)
        self.assertEqual(snap_reset.consecutive_alert_hits, 0)


if __name__ == "__main__":
    unittest.main()
