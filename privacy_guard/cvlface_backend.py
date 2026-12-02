"""CVLface (AdaFace ViT-Base KPRPE / IR-101) を顔認識バックエンドとして利用するモジュール。

顔検出には高精度な InsightFace SCRFD-10GF を使用し、検出された各顔領域を
CVLface アライナー (DFA MobileNet) + CVLface 認識モデル (AdaFace ViT-Base KPRPE) で
特徴量抽出する。左右反転TTA（Test-Time Augmentation）にも対応。
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import importlib.util
import inspect
import logging
import os
import sys
from typing import Any, Callable, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CVLFACE_REPO = "minchul/cvlface_adaface_vit_base_kprpe_webface12m"
DEFAULT_CVLFACE_ALIGNER_REPO = "minchul/cvlface_DFA_mobilenet"


@dataclass
class DetectedRawFace:
    """FaceRecognizer が期待する InsightFace 互換の顔オブジェクト。"""

    bbox: np.ndarray
    det_score: float
    normed_embedding: np.ndarray


def _safe_cache_dirname(repo_id: str) -> str:
    return repo_id.replace("/", "__").replace(":", "_")


def download_cvlface_repo(repo_id: str, cache_root: str) -> str:
    """CVLface の Hugging Face リポジトリをローカルへダウンロードしてディレクトリパスを返す（キャッシュ済みならオフライン即起動）。"""
    local_dir = os.path.join(cache_root, _safe_cache_dirname(repo_id))
    os.makedirs(local_dir, exist_ok=True)

    files_txt_path = os.path.join(local_dir, "files.txt")
    if not os.path.exists(files_txt_path):
        from huggingface_hub import hf_hub_download

        files_txt_path = hf_hub_download(repo_id=repo_id, filename="files.txt", local_dir=local_dir)

    with open(files_txt_path, "r", encoding="utf-8") as f:
        extra_files = [line.strip() for line in f if line.strip()]

    required_files = ["config.json", "wrapper.py", "model.safetensors"]
    missing = [
        fn for fn in dict.fromkeys([*required_files, *extra_files]) if not os.path.exists(os.path.join(local_dir, fn))
    ]
    if missing:
        from huggingface_hub import hf_hub_download

        for filename in missing:
            hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)

    return local_dir


def _rpe_index_forward_torch(input_tensor: Any, index_tensor: Any) -> Any:
    """rpe_index_cpp.forward_gpu の完全互換 PyTorch ネイティブ実装 (CPU/CUDA両対応)。

    Y[b, h, i, j] = input[b, h, i, index[i, j]]
    """
    import torch

    b, h, l_query, _ = input_tensor.shape
    l_key = index_tensor.shape[1]
    idx = index_tensor.to(device=input_tensor.device, dtype=torch.long)
    idx = idx.unsqueeze(0).unsqueeze(0).expand(b, h, l_query, l_key)
    return torch.gather(input_tensor, dim=-1, index=idx)


def _register_rpe_ops_build_paths(local_dir: str) -> None:
    """仮想環境内で rpe_index_cpp を解決し、GPUカーネル未ビルド時は PyTorch ネイティブ実装を補完する。"""
    import types

    pattern = os.path.join(local_dir, "models", "vit_kprpe", "RPE", "rpe_ops", "build", "lib*")
    for build_lib in glob.glob(pattern):
        if os.path.isdir(build_lib) and build_lib not in sys.path:
            sys.path.insert(0, build_lib)

    try:
        import rpe_index_cpp  # type: ignore[import-not-found]
    except ImportError:
        # C++拡張が未ビルドの環境でもビルド不要で動作させる純粋PyTorchフォールバック
        fallback = types.ModuleType("rpe_index_cpp")
        fallback.version = lambda: "1.2.0"  # type: ignore[attr-defined]
        fallback.forward_cpu = _rpe_index_forward_torch  # type: ignore[attr-defined]
        fallback.forward_gpu = _rpe_index_forward_torch  # type: ignore[attr-defined]
        sys.modules["rpe_index_cpp"] = fallback
        return

    if not hasattr(rpe_index_cpp, "forward_gpu"):
        rpe_index_cpp.forward_gpu = _rpe_index_forward_torch


def load_cvlface_hf_model(repo_id: str, cache_root: str, device: Any) -> Any:
    """CVLface の Hugging Face カスタムモデルを wrapper.py 経由で直接読み込み、eval モードで返す。

    transformers 5.x の meta デバイス初期化による互換性問題を回避するため、
    AutoModel.from_pretrained を使わず wrapper.py の ModelConfig / PreTrainedModel を直接初期化する。
    """
    from transformers import PreTrainedModel, PretrainedConfig

    local_dir = download_cvlface_repo(repo_id, cache_root)
    wrapper_path = os.path.join(local_dir, "wrapper.py")
    if not os.path.exists(wrapper_path):
        raise FileNotFoundError(f"wrapper.py が見つかりません: {wrapper_path}")

    _register_rpe_ops_build_paths(local_dir)

    prev_cwd = os.getcwd()
    inserted_sys_path = False
    try:
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)
            inserted_sys_path = True
        os.chdir(local_dir)

        module_name = f"_cvlface_wrapper_{_safe_cache_dirname(repo_id)}"
        spec = importlib.util.spec_from_file_location(module_name, wrapper_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"wrapper.py のロードに失敗しました: {wrapper_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        config_cls = None
        model_cls = None
        for obj in vars(mod).values():
            if not inspect.isclass(obj) or obj.__module__ != module_name:
                continue
            if issubclass(obj, PretrainedConfig) and obj is not PretrainedConfig:
                config_cls = obj
            elif issubclass(obj, PreTrainedModel) and obj is not PreTrainedModel:
                model_cls = obj

        if config_cls is None or model_cls is None:
            raise RuntimeError(f"wrapper.py 内にモデルクラスが見つかりません: {repo_id}")

        cfg = config_cls()
        model = model_cls(cfg)
    finally:
        os.chdir(prev_cwd)
        if inserted_sys_path and local_dir in sys.path:
            sys.path.remove(local_dir)

    model.eval()
    model.to(device)
    return model


def crop_face_square(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
    scale: float = 1.35,
    output_size: int = 112,
) -> np.ndarray:
    """検出された顔 bbox を中心に正方形パディング付きで切り出し、RGB (output_size, output_size) で返す。"""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    side = max(bw, bh) * scale
    half = side * 0.5

    ix1 = int(round(cx - half))
    iy1 = int(round(cy - half))
    ix2 = int(round(cx + half))
    iy2 = int(round(cy + half))

    pad_left = max(0, -ix1)
    pad_top = max(0, -iy1)
    pad_right = max(0, ix2 - w)
    pad_bottom = max(0, iy2 - h)

    sx1 = max(0, ix1)
    sy1 = max(0, iy1)
    sx2 = min(w, ix2)
    sy2 = min(h, iy2)

    crop = frame_bgr[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        crop = np.zeros((output_size, output_size, 3), dtype=np.uint8)
    elif pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_REPLICATE,
        )

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    return resized


def _model_accepts_keypoints(model: Any) -> bool:
    """CVLface モデル（wrapper.py 経由を含む）が keypoints 第2引数を受け取るかを判定する。"""
    candidates = [model]
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
        net = getattr(inner, "net", None)
        if net is not None:
            candidates.append(net)

    for obj in candidates:
        forward = getattr(obj, "forward", None)
        if forward is None:
            continue
        try:
            sig = inspect.signature(forward)
        except (TypeError, ValueError):
            continue
        params = list(sig.parameters.values())
        if any(p.name == "keypoints" for p in params):
            return True
        pos_params = [
            p
            for p in params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) >= 2:
            return True
    return False


def combine_weighted_embeddings(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    weight_a: float = 0.6,
) -> np.ndarray:
    """2つの正規化ベクトルを重み付き連結し、内積が加重コサイン類似度と一致する単位ベクトルを返す。"""
    wa = max(0.0, min(1.0, float(weight_a)))
    wb = 1.0 - wa
    ua = np.asarray(emb_a, dtype=np.float32).reshape(-1)
    ub = np.asarray(emb_b, dtype=np.float32).reshape(-1)
    na = float(np.linalg.norm(ua))
    nb = float(np.linalg.norm(ub))
    if na > 1e-12:
        ua = ua / na
    if nb > 1e-12:
        ub = ub / nb
    combined = np.concatenate([np.sqrt(wa) * ua, np.sqrt(wb) * ub]).astype(np.float32)
    nc = float(np.linalg.norm(combined))
    if nc > 1e-12:
        combined = combined / nc
    return combined


class CVLfaceCompositeEngine:
    """SCRFD 顔検出 + CVLface アライナー + CVLface 認識（＋任意で InsightFace R100 アンサンブル）推論エンジン。"""

    def __init__(
        self,
        detector_app: Any,
        aligner_model: Any,
        rec_model: Any,
        device: Any,
        use_flip_tta: bool = True,
        use_fp16: bool = True,
        ensemble_with_detector_emb: bool = False,
        cvlface_weight: float = 0.6,
    ) -> None:
        self._detector = detector_app
        self._aligner = aligner_model
        self._rec_model = rec_model
        self._device = device
        self._use_flip_tta = bool(use_flip_tta)
        self._use_fp16 = bool(use_fp16) and getattr(device, "type", "cpu") == "cuda"
        self._ensemble_with_detector_emb = bool(ensemble_with_detector_emb)
        self._cvlface_weight = max(0.0, min(1.0, float(cvlface_weight)))
        self._expects_keypoints = _model_accepts_keypoints(rec_model)

    def _preprocess_batch(self, rgb_crops: list[np.ndarray]) -> Any:
        import torch

        # (N, H, W, C) uint8 [0..255] -> (N, C, H, W) float32 [-1..1]
        arr = np.stack(rgb_crops, axis=0).astype(np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        arr = np.transpose(arr, (0, 3, 1, 2))
        return torch.from_numpy(arr).to(self._device)

    def _extract_embedding(self, rgb_crop: np.ndarray) -> np.ndarray:
        import torch

        crops = [rgb_crop, np.ascontiguousarray(rgb_crop[:, ::-1, :])] if self._use_flip_tta else [rgb_crop]
        batch = self._preprocess_batch(crops)

        with torch.inference_mode():
            # アライナーは幾何変換の精度保持のため FP32 で実行
            if self._aligner is not None:
                align_out = self._aligner(batch)
                aligned_x = align_out[0]
                orig_ldmks = align_out[1]
            else:
                aligned_x = batch
                orig_ldmks = None

            if self._use_fp16:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    if self._expects_keypoints and orig_ldmks is not None:
                        emb_tensor = self._rec_model(aligned_x, orig_ldmks)
                    else:
                        emb_tensor = self._rec_model(aligned_x)
            else:
                if self._expects_keypoints and orig_ldmks is not None:
                    emb_tensor = self._rec_model(aligned_x, orig_ldmks)
                else:
                    emb_tensor = self._rec_model(aligned_x)

            # 一部のラッパーが (embedding, norm) タプルを返す場合に対応
            if isinstance(emb_tensor, (tuple, list)):
                emb_tensor = emb_tensor[0]

            emb_np = emb_tensor.detach().float().cpu().numpy().astype(np.float32)

        # 各サンプルを正規化してから平均（TTA時）→ 再正規化
        norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        emb_np = emb_np / norms
        merged = np.mean(emb_np, axis=0)
        final_norm = float(np.linalg.norm(merged))
        if final_norm > 1e-12:
            merged = merged / final_norm
        return merged.astype(np.float32)

    def get(self, img: np.ndarray) -> list[DetectedRawFace]:
        """InsightFace 互換の get(frame) インターフェース。"""
        detected_raw = self._detector.get(img)
        results: list[DetectedRawFace] = []
        for face in detected_raw:
            bbox = np.asarray(face.bbox[:4], dtype=np.float32)
            det_score = float(getattr(face, "det_score", 1.0))
            crop_rgb = crop_face_square(img, bbox, scale=1.35, output_size=112)
            cvl_emb = self._extract_embedding(crop_rgb)

            if self._ensemble_with_detector_emb:
                det_emb = getattr(face, "normed_embedding", None)
                if det_emb is not None and np.asarray(det_emb).size > 0:
                    emb = combine_weighted_embeddings(cvl_emb, det_emb, weight_a=self._cvlface_weight)
                else:
                    emb = cvl_emb
            else:
                emb = cvl_emb

            results.append(
                DetectedRawFace(
                    bbox=bbox,
                    det_score=det_score,
                    normed_embedding=emb,
                )
            )
        return results


def load_cvlface_engine(
    det_model_name: str = "antelopev2",
    det_size: int = 640,
    cvlface_repo_id: str = DEFAULT_CVLFACE_REPO,
    cvlface_aligner_repo_id: str = DEFAULT_CVLFACE_ALIGNER_REPO,
    use_flip_tta: bool = True,
    use_fp16: bool = True,
    ensemble_with_insightface: bool = False,
    cvlface_weight: float = 0.6,
    status_callback: Callable[[str], None] | None = None,
) -> CVLfaceCompositeEngine:
    """SCRFD 顔検出 + CVLface AdaFace（＋任意で InsightFace アンサンブル）エンジンを初期化する。"""
    import torch
    from .recognizer import load_insightface_model

    def notify(msg: str) -> None:
        logger.info(msg)
        if status_callback:
            status_callback(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = os.path.join(os.path.expanduser("~"), ".cvlface_cache")
    os.makedirs(cache_root, exist_ok=True)

    det_modules = ["detection", "recognition"] if ensemble_with_insightface else ["detection"]
    mode_desc = "SCRFD検出+ArcFace R100認識" if ensemble_with_insightface else "SCRFD検出のみ"
    notify(f"[1/3] InsightFace ({det_model_name} / {mode_desc}) を初期化中...")
    detector = load_insightface_model(
        model_name=det_model_name,
        det_size=det_size,
        allowed_modules=det_modules,
        status_callback=status_callback,
    )

    notify(f"[2/3] CVLface アライナー ({cvlface_aligner_repo_id}) を読み込み中...")
    aligner = load_cvlface_hf_model(cvlface_aligner_repo_id, cache_root, device)

    notify(f"[3/3] CVLface 認識モデル ({cvlface_repo_id}) を読み込み中（device={device}）...")
    rec_model = load_cvlface_hf_model(cvlface_repo_id, cache_root, device)

    tta_label = "有効" if use_flip_tta else "無効"
    fp16_label = "FP16" if (use_fp16 and device.type == "cuda") else "FP32"
    ens_label = f"アンサンブル (CVLface {cvlface_weight:.0%} + {det_model_name} {1.0 - cvlface_weight:.0%})" if ensemble_with_insightface else "CVLface単体"
    notify(f"高精度認識エンジンの準備が完了しました（{ens_label} / 反転TTA: {tta_label} / {fp16_label}）。")

    return CVLfaceCompositeEngine(
        detector_app=detector,
        aligner_model=aligner,
        rec_model=rec_model,
        device=device,
        use_flip_tta=use_flip_tta,
        use_fp16=use_fp16,
        ensemble_with_detector_emb=ensemble_with_insightface,
        cvlface_weight=cvlface_weight,
    )
