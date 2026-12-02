"""アプリケーション設定の読み込み・検証・保存を管理するモジュール。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import logging
import math
import os
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_FILENAME = "config.json"
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def atomic_replace_with_retry(tmp_path: str, dst_path: str, retries: int = 5) -> None:
    """OneDrive等の一時ファイルロックに耐性のあるアトミック置換。"""
    delay = 0.05
    try:
        for attempt in range(retries):
            try:
                os.replace(tmp_path, dst_path)
                return
            except PermissionError:
                if attempt == retries - 1:
                    raise
                time.sleep(delay)
                delay = min(0.3, delay * 2)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _clamp_finite(value: float, min_val: float, max_val: float, default: float) -> float:
    if not math.isfinite(value):
        return default
    return max(min_val, min(max_val, value))


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean string: {value!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    raise ValueError(f"Invalid boolean value: {value!r}")


@dataclass
class AppConfig:
    """覗き見防止アプリの設定値。"""

    # 顔認識・判定設定
    recognition_backend: str = "ensemble"  # "ensemble" | "cvlface" | "insightface"
    model_name: str = "antelopev2"
    cvlface_repo_id: str = "minchul/cvlface_adaface_vit_base_kprpe_webface12m"
    cvlface_aligner_repo_id: str = "minchul/cvlface_DFA_mobilenet"
    ensemble_cvlface_weight: float = 0.60
    use_flip_tta: bool = True
    use_fp16: bool = True
    match_top_k: int = 2
    similarity_threshold: float = 0.32
    min_det_score: float = 0.50
    min_face_size_px: int = 40
    process_every_n_frames: int = 3
    det_size: int = 640

    # 人体（背後・見切れ）検知設定
    enable_person_detection: bool = True
    person_model: str = "fasterrcnn_resnet50_fpn_v2"  # "fasterrcnn_resnet50_fpn_v2" | "fasterrcnn_mobilenet_v3"
    person_det_score: float = 0.85
    min_person_area_ratio: float = 0.05

    # 高精度補助設定（暗所補正・外れ値除去・なりすまし防止・本人定着連続性）
    enable_low_light_enhancement: bool = True
    enable_liveness_check: bool = True
    owner_outlier_min_sim: float = 0.0
    owner_continuity_seconds: float = 3.0
    owner_continuity_margin: float = 0.07

    # 警報デバウンス・ヒステリシス設定
    alert_confirm_frames: int = 2
    alert_hold_seconds: float = 1.5

    # ログ保存設定
    save_cooldown_seconds: float = 2.0
    max_intruder_logs: int = 200
    save_annotated_log: bool = True

    # カメラ設定
    camera_index: int = 0
    camera_reconnect_interval: float = 2.0

    # UI・警告表示設定
    multi_monitor_alert: bool = True
    alert_title: str = "覗き見警戒中"
    alert_color: str = "#C62828"
    minimize_on_start: bool = True
    show_preview_on_start: bool = False

    # パス設定（ベースディレクトリからの相対パスまたは絶対パス）
    owner_faces_dir: str = "owner_faces"
    intruder_save_dir: str = "intruder_log"
    cache_file: str = "owner_embeddings_cache.npz"

    def validate(self) -> "AppConfig":
        """設定値を安全な範囲に正規化する。"""
        backend = str(self.recognition_backend or "").strip().lower()
        self.recognition_backend = backend if backend in ("ensemble", "cvlface", "insightface") else "ensemble"
        self.model_name = str(self.model_name or "").strip() or "antelopev2"
        self.cvlface_repo_id = (
            str(self.cvlface_repo_id or "").strip() or "minchul/cvlface_adaface_vit_base_kprpe_webface12m"
        )
        self.cvlface_aligner_repo_id = (
            str(self.cvlface_aligner_repo_id or "").strip() or "minchul/cvlface_DFA_mobilenet"
        )
        self.ensemble_cvlface_weight = round(
            _clamp_finite(float(self.ensemble_cvlface_weight), 0.10, 0.90, 0.60), 2
        )
        self.use_flip_tta = bool(self.use_flip_tta)
        self.use_fp16 = bool(self.use_fp16)
        self.match_top_k = max(1, min(10, int(self.match_top_k)))
        self.similarity_threshold = round(_clamp_finite(float(self.similarity_threshold), 0.10, 0.85, 0.32), 3)
        self.min_det_score = round(_clamp_finite(float(self.min_det_score), 0.10, 0.99, 0.50), 3)
        self.min_face_size_px = max(0, min(500, int(self.min_face_size_px)))
        self.process_every_n_frames = max(1, min(30, int(self.process_every_n_frames)))
        self.det_size = max(160, min(1280, int(self.det_size)))
        self.det_size = max(160, (self.det_size // 32) * 32)

        self.enable_person_detection = bool(self.enable_person_detection)
        pmodel = str(self.person_model or "").strip().lower()
        self.person_model = (
            pmodel
            if pmodel in ("fasterrcnn_resnet50_fpn_v2", "fasterrcnn_mobilenet_v3")
            else "fasterrcnn_resnet50_fpn_v2"
        )
        self.person_det_score = round(_clamp_finite(float(self.person_det_score), 0.25, 0.98, 0.85), 2)
        self.min_person_area_ratio = round(
            _clamp_finite(float(self.min_person_area_ratio), 0.0, 0.50, 0.05), 4
        )
        self.enable_low_light_enhancement = bool(self.enable_low_light_enhancement)
        self.enable_liveness_check = bool(self.enable_liveness_check)
        self.owner_outlier_min_sim = round(
            _clamp_finite(float(self.owner_outlier_min_sim), 0.0, 0.80, 0.0), 3
        )
        self.owner_continuity_seconds = round(
            _clamp_finite(float(self.owner_continuity_seconds), 0.0, 15.0, 3.0), 2
        )
        self.owner_continuity_margin = round(
            _clamp_finite(float(self.owner_continuity_margin), 0.0, 0.20, 0.07), 3
        )

        self.alert_confirm_frames = max(1, min(15, int(self.alert_confirm_frames)))
        self.alert_hold_seconds = round(_clamp_finite(float(self.alert_hold_seconds), 0.0, 30.0, 1.5), 2)

        self.save_cooldown_seconds = round(_clamp_finite(float(self.save_cooldown_seconds), 0.5, 60.0, 2.0), 2)
        self.max_intruder_logs = max(0, min(10000, int(self.max_intruder_logs)))
        self.save_annotated_log = bool(self.save_annotated_log)

        self.camera_index = max(0, int(self.camera_index))
        self.camera_reconnect_interval = round(
            _clamp_finite(float(self.camera_reconnect_interval), 0.5, 30.0, 2.0), 2
        )

        self.multi_monitor_alert = bool(self.multi_monitor_alert)
        self.alert_title = str(self.alert_title or "覗き見警戒中")
        color_str = str(self.alert_color or "").strip()
        self.alert_color = color_str if HEX_COLOR_RE.match(color_str) else "#C62828"
        self.minimize_on_start = bool(self.minimize_on_start)
        self.show_preview_on_start = bool(self.show_preview_on_start)

        self.owner_faces_dir = str(self.owner_faces_dir or "owner_faces")
        self.intruder_save_dir = str(self.intruder_save_dir or "intruder_log")
        self.cache_file = str(self.cache_file or "owner_embeddings_cache.npz")
        return self

    def resolve_path(self, base_dir: str, rel_or_abs: str) -> str:
        """相対パスならベースディレクトリ基準で絶対パスへ解決する。"""
        if os.path.isabs(rel_or_abs):
            return rel_or_abs
        return os.path.join(base_dir, rel_or_abs)

    def cache_model_id(self) -> str:
        """オーナー顔キャッシュの整合性チェックに使う一意のモデル識別子を返す。"""
        tta = "tta1" if self.use_flip_tta else "tta0"
        if self.recognition_backend == "ensemble":
            return (
                f"ensemble:{self.cvlface_repo_id}:{self.cvlface_aligner_repo_id}:"
                f"{self.model_name}:w{self.ensemble_cvlface_weight:.2f}:{tta}"
            )
        if self.recognition_backend == "cvlface":
            return f"cvlface:{self.cvlface_repo_id}:{self.cvlface_aligner_repo_id}:{tta}"
        return f"insightface:{self.model_name}"

    @classmethod
    def load(cls, path: str) -> "AppConfig":
        """JSONファイルから設定を読み込む。ファイルが無ければデフォルトを作成して返す。"""
        if not os.path.exists(path):
            cfg = cls().validate()
            try:
                cfg.save(path)
            except OSError as exc:
                logger.warning("初期設定ファイルの保存に失敗しました (%s): %s", path, exc)
            return cfg

        try:
            with open(path, "r", encoding="utf-8") as f:
                raw: dict[str, Any] = json.load(f)
            if not isinstance(raw, dict):
                raise ValueError("設定ファイルのルートはJSONオブジェクトである必要があります。")
        except Exception as exc:
            logger.warning("設定ファイルの読み込みに失敗したためデフォルトを使用します (%s): %s", path, exc)
            return cls().validate()

        valid_field_names = {f.name for f in fields(cls)}
        kwargs: dict[str, Any] = {}
        defaults = asdict(cls())
        for key, value in raw.items():
            if key not in valid_field_names:
                logger.debug("未知の設定キーを無視します: %s", key)
                continue
            default_val = defaults[key]
            try:
                if isinstance(default_val, bool):
                    kwargs[key] = _parse_bool(value)
                elif isinstance(default_val, int):
                    if isinstance(value, bool):
                        raise TypeError("bool is not accepted for int field")
                    kwargs[key] = int(value)
                elif isinstance(default_val, float):
                    if isinstance(value, bool):
                        raise TypeError("bool is not accepted for float field")
                    fval = float(value)
                    if not math.isfinite(fval):
                        raise ValueError("non-finite float")
                    kwargs[key] = fval
                elif isinstance(default_val, str):
                    kwargs[key] = str(value)
                else:
                    kwargs[key] = value
            except (TypeError, ValueError):
                logger.warning("設定キー %s の値が不正です (%r)。デフォルト値を使用します。", key, value)

        return cls(**kwargs).validate()

    def save(self, path: str) -> None:
        """設定をJSONファイルへ安全に保存する（一時ファイル経由のアトミック置換）。"""
        self.validate()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
        atomic_replace_with_retry(tmp_path, path)
