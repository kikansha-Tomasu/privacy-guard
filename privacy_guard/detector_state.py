"""誤検知によるチラつきを防ぐデバウンス・ヒステリシス付き警戒ステートマシン。"""

from __future__ import annotations

from dataclasses import dataclass
import time


@dataclass(frozen=True)
class EvaluationInput:
    """1回の推論フレームから得られる判定入力。"""

    face_count: int
    has_intruder: bool
    person_count: int = 0
    reason: str = ""
    reason_ascii: str = ""
    min_similarity: float | None = None


@dataclass(frozen=True)
class AlertStateSnapshot:
    """現在の警戒状態スナップショット。"""

    alert_active: bool
    paused: bool
    pause_remaining_seconds: float
    reason: str
    reason_ascii: str
    consecutive_alert_hits: int


class AlertStateMachine:
    """連続検知・ホールド時間・一時停止を管理するステートマシン。"""

    def __init__(
        self,
        confirm_frames: int = 2,
        hold_seconds: float = 1.5,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.hold_seconds = max(0.0, float(hold_seconds))

        self._alert_active: bool = False
        self._consecutive_hits: int = 0
        self._last_threat_time: float = 0.0
        self._reason: str = ""
        self._reason_ascii: str = ""

        self._manual_paused: bool = False
        self._pause_until: float | None = None

    def update_parameters(self, confirm_frames: int, hold_seconds: float) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.hold_seconds = max(0.0, float(hold_seconds))

    def set_manual_pause(self, paused: bool) -> None:
        """手動での一時停止/再開を切り替える。"""
        self._manual_paused = bool(paused)
        self._pause_until = None
        if self._manual_paused:
            self._clear_alert_internal()

    def pause_for(self, seconds: float, now: float | None = None) -> None:
        """指定秒数だけ一時停止する（時間経過後に自動で監視再開）。"""
        current = time.monotonic() if now is None else now
        self._manual_paused = False
        self._pause_until = current + max(0.0, float(seconds))
        self._clear_alert_internal()

    def resume(self) -> None:
        """一時停止を解除し監視を再開する。"""
        self._manual_paused = False
        self._pause_until = None

    def is_paused(self, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        if self._manual_paused:
            return True
        if self._pause_until is not None:
            if current < self._pause_until:
                return True
            self._pause_until = None
        return False

    def pause_remaining(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        if self._manual_paused:
            return float("inf")
        if self._pause_until is not None and current < self._pause_until:
            return max(0.0, self._pause_until - current)
        return 0.0

    def reset_alert(self) -> None:
        """カメラ切断時などに残留する警戒状態をクリアする。"""
        self._clear_alert_internal()

    def _clear_alert_internal(self) -> None:
        self._alert_active = False
        self._consecutive_hits = 0
        self._reason = ""
        self._reason_ascii = ""

    def update(self, evaluation: EvaluationInput, now: float | None = None) -> AlertStateSnapshot:
        """新しい推論結果を反映して最新の警戒状態を返す。"""
        current = time.monotonic() if now is None else now

        if self.is_paused(current):
            self._clear_alert_internal()
            return self.snapshot(current)

        is_threat = evaluation.face_count > 1 or evaluation.person_count > 1 or evaluation.has_intruder

        if is_threat:
            self._consecutive_hits += 1
            self._last_threat_time = current
            if evaluation.reason:
                self._reason = evaluation.reason
                self._reason_ascii = evaluation.reason_ascii or evaluation.reason
            if self._consecutive_hits >= self.confirm_frames:
                self._alert_active = True
        else:
            self._consecutive_hits = 0
            if self._alert_active:
                elapsed_since_threat = current - self._last_threat_time
                if elapsed_since_threat >= self.hold_seconds:
                    self._alert_active = False
                    self._reason = ""
                    self._reason_ascii = ""

        return self.snapshot(current)

    def tick(self, now: float | None = None) -> AlertStateSnapshot:
        """推論スキップフレームでもホールド時間切れ・一時停止満了を反映する。"""
        current = time.monotonic() if now is None else now
        if self.is_paused(current):
            self._clear_alert_internal()
            return self.snapshot(current)

        if self._alert_active and self._consecutive_hits == 0:
            if (current - self._last_threat_time) >= self.hold_seconds:
                self._alert_active = False
                self._reason = ""
                self._reason_ascii = ""
        return self.snapshot(current)

    def snapshot(self, now: float | None = None) -> AlertStateSnapshot:
        current = time.monotonic() if now is None else now
        paused = self.is_paused(current)
        return AlertStateSnapshot(
            alert_active=self._alert_active and not paused,
            paused=paused,
            pause_remaining_seconds=self.pause_remaining(current),
            reason=self._reason if (self._alert_active and not paused) else "",
            reason_ascii=self._reason_ascii if (self._alert_active and not paused) else "",
            consecutive_alert_hits=self._consecutive_hits,
        )
