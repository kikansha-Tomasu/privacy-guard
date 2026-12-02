"""InsightFaceラッパー、オーナー顔の差分キャッシュ管理、高速類似度判定モジュール。"""

from __future__ import annotations

from dataclasses import dataclass
import datetime
import logging
import os
import threading
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .config import atomic_replace_with_retry
from .detector_state import EvaluationInput
from .image_io import imread_unicode, imwrite_unicode, list_image_files

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
DEFAULT_MODEL_NAME = "antelopev2"
ALLOWED_INSIGHTFACE_MODULES = ["detection", "recognition"]


class FaceEngineProtocol(Protocol):
    """InsightFace互換の推論エンジンインターフェース（テスト用モック注入にも対応）。"""

    def get(self, img: np.ndarray) -> Sequence[Any]:
        ...


@dataclass(frozen=True)
class DetectedFace:
    """フィルタ通過後の顔検出・照合結果。"""

    bbox: tuple[float, float, float, float]
    det_score: float
    similarity: float
    is_owner: bool
    embedding: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox": self.bbox,
            "det_score": self.det_score,
            "similarity": self.similarity,
            "is_owner": self.is_owner,
        }


@dataclass(frozen=True)
class CacheLoadStats:
    """オーナー顔読み込み・キャッシュ統計。"""

    total_files: int
    loaded_from_cache: int
    newly_computed: int
    failed_files: int
    total_embeddings: int
    outliers_removed: int = 0


def _file_signature(path: str) -> str:
    stat = os.stat(path)
    return f"{os.path.basename(path)}|{stat.st_size}|{stat.st_mtime_ns}"


def _normalize_embedding(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return arr / norm


def select_onnx_providers() -> list[Any]:
    """利用可能なONNX Runtimeプロバイダを優先順に返す（CUDA初回探索の30秒超フリーズを防ぐためHEURISTIC指定）。"""
    try:
        import onnxruntime as ort

        available = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]

    providers: list[Any] = []
    if "CUDAExecutionProvider" in available:
        providers.append(("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}))
    if "CPUExecutionProvider" in available or not providers:
        providers.append("CPUExecutionProvider")
    return providers


def _flatten_nested_insightface_dir(model_name: str) -> bool:
    """antelopev2.zip 等の二重ネスト展開 (models/<name>/<name>/*.onnx) を自動修復する。"""
    import shutil

    model_dir = os.path.join(os.path.expanduser("~"), ".insightface", "models", model_name)
    nested_dir = os.path.join(model_dir, model_name)
    if not os.path.isdir(nested_dir):
        return False

    moved = False
    for entry in os.scandir(nested_dir):
        if entry.is_file() and entry.name.lower().endswith(".onnx"):
            dst = os.path.join(model_dir, entry.name)
            if not os.path.exists(dst):
                shutil.move(entry.path, dst)
                moved = True
    return moved


def load_insightface_model(
    model_name: str = DEFAULT_MODEL_NAME,
    det_size: int = 640,
    allowed_modules: Sequence[str] | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> FaceEngineProtocol:
    """InsightFace (ArcFace) モデルを初期化して返す。不要モジュールを除外し、CUDA失敗時はCPUへフォールバック。"""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    from insightface.app import FaceAnalysis

    def notify(msg: str) -> None:
        logger.info(msg)
        if status_callback:
            status_callback(msg)

    modules = list(ALLOWED_INSIGHTFACE_MODULES if allowed_modules is None else allowed_modules)
    providers = select_onnx_providers()
    provider_names = [p[0] if isinstance(p, tuple) else str(p) for p in providers]
    notify(
        f"AIモデル ({model_name}, modules={','.join(modules)}) を初期化中... プロバイダ: {', '.join(provider_names)}"
    )

    _flatten_nested_insightface_dir(model_name)

    def _init_app(prov: list[Any], ctx_id: int) -> FaceEngineProtocol:
        try:
            app = FaceAnalysis(name=model_name, providers=prov, allowed_modules=modules)
        except AssertionError:
            # 初回ダウンロード直後に二重ネストされた場合は修復して再試行
            if _flatten_nested_insightface_dir(model_name):
                logger.info("二重ネストされたモデルディレクトリ (%s) を自動修復しました。", model_name)
                app = FaceAnalysis(name=model_name, providers=prov, allowed_modules=modules)
            else:
                raise
        app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
        return app

    try:
        ctx_id = 0 if "CUDAExecutionProvider" in provider_names else -1
        app = _init_app(providers, ctx_id)
        notify("AIモデルの読み込みが完了しました。")
        return app
    except Exception as exc:
        if providers != ["CPUExecutionProvider"]:
            logger.warning("GPUプロバイダでの初期化に失敗したためCPUへフォールバックします: %s", exc)
            notify("GPU初期化に失敗したためCPUモードで再初期化中...")
            app = _init_app(["CPUExecutionProvider"], -1)
            notify("AIモデルの読み込みが完了しました（CPUモード）。")
            return app
        raise


def load_recognition_engine(
    config: Any,
    status_callback: Callable[[str], None] | None = None,
) -> FaceEngineProtocol:
    """設定に応じて Ensemble / CVLface / InsightFace 推論エンジンを初期化する。"""
    backend = getattr(config, "recognition_backend", "ensemble")
    if backend in ("ensemble", "cvlface"):
        from .cvlface_backend import load_cvlface_engine

        return load_cvlface_engine(
            det_model_name=config.model_name,
            det_size=config.det_size,
            cvlface_repo_id=config.cvlface_repo_id,
            cvlface_aligner_repo_id=config.cvlface_aligner_repo_id,
            use_flip_tta=config.use_flip_tta,
            use_fp16=getattr(config, "use_fp16", True),
            ensemble_with_insightface=(backend == "ensemble"),
            cvlface_weight=getattr(config, "ensemble_cvlface_weight", 0.60),
            status_callback=status_callback,
        )
    return load_insightface_model(
        model_name=config.model_name,
        det_size=config.det_size,
        status_callback=status_callback,
    )


class FaceRecognizer:
    """オーナー顔の登録・キャッシュ管理とフレーム単位の顔認識を行うクラス。"""

    def __init__(
        self,
        engine: FaceEngineProtocol,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self._engine = engine
        self.model_name = model_name
        self._engine_lock = threading.Lock()
        self._lock = threading.RLock()
        self._signatures: list[str] = []
        self._owner_matrix: np.ndarray | None = None  # shape: (N, D), float32
        self._owner_centroid: np.ndarray | None = None  # shape: (D,), float32

    @staticmethod
    def _compute_centroid(matrix: np.ndarray | None) -> np.ndarray | None:
        if matrix is None or matrix.shape[0] == 0:
            return None
        mean_vec = np.mean(matrix, axis=0)
        return _normalize_embedding(mean_vec)

    @staticmethod
    def _filter_outliers(
        signatures: list[str],
        embeddings: list[np.ndarray],
        min_neighbor_sim: float,
    ) -> tuple[list[str], list[np.ndarray], int]:
        """どの他画像とも全く似ていない完全な孤立外れ値のみを除外する。

        マスク着用・眼鏡・別照明などの正規サブクラスタ（仲間同士で高類似度）は保持する。
        """
        if min_neighbor_sim <= 0.0 or len(embeddings) <= 3:
            return signatures, embeddings, 0

        mat = np.vstack(embeddings).astype(np.float32)
        sim_mat = mat @ mat.T
        np.fill_diagonal(sim_mat, -1.0)
        nearest_sims = np.max(sim_mat, axis=1)

        keep_indices = [i for i, s in enumerate(nearest_sims.tolist()) if s >= min_neighbor_sim]
        if len(keep_indices) < 3:
            top3 = np.argsort(nearest_sims)[-3:].tolist()
            keep_indices = sorted(top3)

        removed = len(embeddings) - len(keep_indices)
        if removed > 0:
            kept_set = set(keep_indices)
            dropped_names = [signatures[i].split("|")[0] for i in range(len(signatures)) if i not in kept_set]
            logger.warning(
                "オーナー顔の孤立外れ値 %d 枚を照合対象から自動除外しました (しきい値 %.2f): %s",
                removed,
                min_neighbor_sim,
                ", ".join(dropped_names[:5]) + ("..." if len(dropped_names) > 5 else ""),
            )
        new_sigs = [signatures[i] for i in keep_indices]
        new_embs = [embeddings[i] for i in keep_indices]
        return new_sigs, new_embs, removed

    def _run_engine(self, img: np.ndarray) -> Sequence[Any]:
        with self._engine_lock:
            return self._engine.get(img)

    @property
    def owner_count(self) -> int:
        with self._lock:
            return 0 if self._owner_matrix is None else int(self._owner_matrix.shape[0])

    def _load_cache(self, cache_path: str) -> dict[str, np.ndarray]:
        if not cache_path or not os.path.exists(cache_path):
            return {}
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                version = int(data["version"][0])
                cached_model = str(data["model_name"][0])
                if version != CACHE_VERSION or cached_model != self.model_name:
                    logger.info("キャッシュのバージョンまたはモデルが異なるため再構築します。")
                    return {}
                keys = [str(k) for k in data["keys"].tolist()]
                embeddings = np.asarray(data["embeddings"], dtype=np.float32)
                if embeddings.ndim != 2 or len(keys) != embeddings.shape[0]:
                    return {}
                return {k: embeddings[i] for i, k in enumerate(keys)}
        except Exception as exc:
            logger.warning("キャッシュ読み込みに失敗したため再構築します (%s): %s", cache_path, exc)
            return {}

    def _save_cache(self, cache_path: str, signatures: list[str], matrix: np.ndarray | None) -> None:
        if not cache_path:
            return
        try:
            parent = os.path.dirname(os.path.abspath(cache_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp_path = f"{cache_path}.tmp.npz"
            if matrix is None or len(signatures) == 0:
                emb_arr = np.empty((0, 512), dtype=np.float32)
                key_arr = np.array([], dtype=str)
            else:
                emb_arr = np.asarray(matrix, dtype=np.float32)
                key_arr = np.array(signatures, dtype=str)
            np.savez(
                tmp_path,
                version=np.array([CACHE_VERSION], dtype=np.int32),
                model_name=np.array([self.model_name], dtype=str),
                keys=key_arr,
                embeddings=emb_arr,
            )
            atomic_replace_with_retry(tmp_path, cache_path)
        except Exception as exc:
            logger.warning("オーナー顔キャッシュの保存に失敗しました (%s): %s", cache_path, exc)

    def load_owner_faces(
        self,
        owner_dir: str,
        cache_path: str | None = None,
        force_rebuild: bool = False,
        owner_outlier_min_sim: float = 0.0,
        progress_callback: Callable[[str], None] | None = None,
    ) -> CacheLoadStats:
        """owner_facesフォルダからオーナーEmbeddingを読み込む（差分キャッシュ対応）。"""
        image_paths = list_image_files(owner_dir)
        cached_map = {} if (force_rebuild or not cache_path) else self._load_cache(cache_path)

        signatures: list[str] = []
        embeddings: list[np.ndarray] = []
        loaded_from_cache = 0
        newly_computed = 0
        failed_files = 0
        cache_dirty = force_rebuild

        total = len(image_paths)
        if progress_callback:
            progress_callback(f"オーナー顔画像を読み込み中 ({total}枚)...")

        for idx, path in enumerate(image_paths, start=1):
            try:
                sig = _file_signature(path)
            except OSError:
                failed_files += 1
                continue

            if sig in cached_map:
                norm_cached = _normalize_embedding(cached_map[sig])
                if norm_cached is not None:
                    signatures.append(sig)
                    embeddings.append(norm_cached)
                    loaded_from_cache += 1
                    continue
                cache_dirty = True

            img = imread_unicode(path)
            if img is None:
                logger.warning("画像読み込み失敗: %s", os.path.basename(path))
                failed_files += 1
                continue

            faces = self._run_engine(img)
            if not faces:
                logger.info("顔が検出されませんでした: %s", os.path.basename(path))
                failed_files += 1
                continue

            largest = max(
                faces,
                key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0])) * max(0.0, float(f.bbox[3] - f.bbox[1])),
            )
            emb = _normalize_embedding(largest.normed_embedding)
            if emb is None:
                logger.warning("無効なEmbeddingをスキップしました: %s", os.path.basename(path))
                failed_files += 1
                continue
            signatures.append(sig)
            embeddings.append(emb)
            newly_computed += 1
            cache_dirty = True

            if progress_callback and (newly_computed % 5 == 0 or idx == total):
                progress_callback(f"オーナー顔を解析中... ({idx}/{total})")

        # 削除されたファイルがキャッシュに残っていた場合もキャッシュ更新対象
        if len(cached_map) != len(signatures):
            cache_dirty = True

        # キャッシュには全有効ファイルのEmbeddingを保存（次回再計算を防ぐ）
        raw_matrix = np.vstack(embeddings).astype(np.float32) if embeddings else None
        if cache_path and cache_dirty:
            self._save_cache(cache_path, signatures, raw_matrix)

        # 照合用には孤立外れ値のみ除外（マスク・眼鏡等のサブクラスタはすべて保持）
        filtered_sigs, filtered_embs, outliers_removed = self._filter_outliers(
            signatures, embeddings, min_neighbor_sim=owner_outlier_min_sim
        )
        clean_matrix = np.vstack(filtered_embs).astype(np.float32) if filtered_embs else None
        centroid = self._compute_centroid(clean_matrix)

        with self._lock:
            self._signatures = filtered_sigs
            self._owner_matrix = clean_matrix
            self._owner_centroid = centroid

        stats = CacheLoadStats(
            total_files=total,
            loaded_from_cache=loaded_from_cache,
            newly_computed=newly_computed,
            failed_files=failed_files,
            total_embeddings=len(filtered_embs),
            outliers_removed=outliers_removed,
        )
        logger.info(
            "オーナー顔読み込み完了: 有効=%d (キャッシュ=%d, 新規計算=%d, 失敗=%d, 外れ値除外=%d)",
            stats.total_embeddings,
            stats.loaded_from_cache,
            stats.newly_computed,
            stats.failed_files,
            stats.outliers_removed,
        )
        return stats

    def register_face_from_frame(
        self,
        frame: np.ndarray,
        owner_dir: str,
        cache_path: str | None = None,
        min_det_score: float = 0.5,
    ) -> tuple[bool, str]:
        """現在のカメラフレームから最大の顔を抽出し、オーナーとして即時登録する。"""
        faces = self._run_engine(frame)
        valid_faces = [
            f for f in faces if float(getattr(f, "det_score", 1.0)) >= min_det_score
        ]
        if not valid_faces:
            return False, "フレーム内に十分な信頼度の顔が検出されませんでした。"

        largest = max(
            valid_faces,
            key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0])) * max(0.0, float(f.bbox[3] - f.bbox[1])),
        )
        emb = _normalize_embedding(largest.normed_embedding)
        if emb is None:
            return False, "顔特徴量の抽出に失敗しました。もう一度お試しください。"

        os.makedirs(owner_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        save_path = os.path.join(owner_dir, f"owner_{ts}.jpg")
        if not imwrite_unicode(save_path, frame):
            return False, "オーナー画像の保存に失敗しました。"

        sig = _file_signature(save_path)
        with self._lock:
            self._signatures.append(sig)
            if self._owner_matrix is None:
                self._owner_matrix = emb.reshape(1, -1)
            else:
                self._owner_matrix = np.vstack([self._owner_matrix, emb.reshape(1, -1)]).astype(np.float32)
            self._owner_centroid = self._compute_centroid(self._owner_matrix)
            sigs_copy = list(self._signatures)
            matrix_copy = self._owner_matrix.copy()

        if cache_path:
            self._save_cache(cache_path, sigs_copy, matrix_copy)

        return True, f"オーナー顔を登録しました ({os.path.basename(save_path)})"

    def analyze_frame(
        self,
        frame: np.ndarray,
        similarity_threshold: float = 0.32,
        min_det_score: float = 0.50,
        min_face_size_px: int = 40,
        match_top_k: int = 2,
        person_count: int = 0,
    ) -> tuple[list[DetectedFace], EvaluationInput]:
        """フレーム内の顔を検出・照合し、検出結果一覧と警戒判定入力を返す。"""
        raw_faces = self._run_engine(frame)

        with self._lock:
            owner_matrix = self._owner_matrix

        top_k = max(1, int(match_top_k))
        detected: list[DetectedFace] = []
        for face in raw_faces:
            det_score = float(getattr(face, "det_score", 1.0))
            if det_score < min_det_score:
                continue

            x1, y1, x2, y2 = [float(v) for v in face.bbox[:4]]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if min(w, h) < min_face_size_px:
                continue

            emb = _normalize_embedding(face.normed_embedding)
            if emb is None:
                match_sim = 0.0
                emb_arr = np.zeros(1, dtype=np.float32)
            else:
                emb_arr = emb
                if owner_matrix is not None and owner_matrix.shape[0] > 0:
                    sims = owner_matrix @ emb
                    k = min(top_k, int(sims.shape[0]))
                    if k <= 1:
                        match_sim = float(np.max(sims))
                    else:
                        top_vals = np.partition(sims, -k)[-k:]
                        max_sim = float(np.max(top_vals))
                        mean_top_k = float(np.mean(top_vals))
                        # サブクラスタ（マスク・眼鏡・角度違い）に強い最大値重視＋Top-K補助
                        match_sim = 0.75 * max_sim + 0.25 * mean_top_k
                else:
                    match_sim = 0.0

            is_owner = match_sim >= similarity_threshold
            detected.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    det_score=det_score,
                    similarity=match_sim,
                    is_owner=is_owner,
                    embedding=emb_arr,
                )
            )

        face_count = len(detected)
        unknown_faces = [f for f in detected if not f.is_owner]
        min_sim = min((f.similarity for f in detected), default=None)

        has_intruder = len(unknown_faces) > 0
        reason = ""
        reason_ascii = ""
        if (face_count > 1 or person_count > 1) and has_intruder:
            worst = min(f.similarity for f in unknown_faces)
            people = max(face_count, person_count)
            reason = f"複数人・未登録の人物を検知 ({people}人 / 類似度 {worst:.2f})"
            reason_ascii = f"MULTI+UNKNOWN ({people} people, sim={worst:.2f})"
        elif face_count > 1:
            reason = f"複数人の顔を検知 ({face_count}人)"
            reason_ascii = f"MULTIPLE FACES ({face_count})"
        elif person_count > 1:
            reason = f"背後・複数人を検知 (人体 {person_count}人)"
            reason_ascii = f"MULTIPLE PERSONS ({person_count})"
        elif has_intruder:
            worst = min(f.similarity for f in unknown_faces)
            reason = f"未登録の人物を検知 (類似度 {worst:.2f})"
            reason_ascii = f"UNKNOWN PERSON (sim={worst:.2f})"

        evaluation = EvaluationInput(
            face_count=face_count,
            has_intruder=has_intruder,
            person_count=person_count,
            reason=reason,
            reason_ascii=reason_ascii,
            min_similarity=min_sim,
        )
        return detected, evaluation
