from dataclasses import dataclass
import unittest

import numpy as np
import torch

from privacy_guard.config import AppConfig
from privacy_guard.cvlface_backend import (
    CVLfaceCompositeEngine,
    _rpe_index_forward_torch,
    combine_weighted_embeddings,
    crop_face_square,
)
from privacy_guard.person_detector import TorchvisionPersonDetector


@dataclass
class _StubDetFace:
    bbox: tuple[float, float, float, float]
    det_score: float = 0.95


class _StubDetector:
    def get(self, _img: np.ndarray):
        return [_StubDetFace(bbox=(10, 10, 90, 90), det_score=0.92)]


class _StubAligner(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.last_batch_size = 0

    def forward(self, x: torch.Tensor):
        self.last_batch_size = int(x.shape[0])
        ldmks = torch.zeros((x.shape[0], 5, 2), dtype=torch.float32)
        return x, ldmks, ldmks, None, None, None


class _StubKprpeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.received_keypoints = False

    def forward(self, x: torch.Tensor, keypoints: torch.Tensor):
        self.received_keypoints = keypoints is not None
        # 各サンプルに異なる単位ベクトルを返してTTA平均を検証
        out = torch.zeros((x.shape[0], 4), dtype=torch.float32)
        out[0, 0] = 1.0
        if x.shape[0] > 1:
            out[1, 1] = 1.0
        return out


class _StubSingleArgModel(torch.nn.Module):
    def forward(self, x: torch.Tensor):
        out = torch.zeros((x.shape[0], 4), dtype=torch.float32)
        out[:, 2] = 1.0
        return out


class _StubVarargsWrapper(torch.nn.Module):
    """wrapper.py のように *args, **kwargs でラップされた KPRPE モデルを再現。"""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.model = inner

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class TestCVLfaceBackend(unittest.TestCase):
    def test_crop_face_square_handles_edge_padding(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :, 2] = 200  # BGR Red -> RGB channel 0
        crop = crop_face_square(frame, bbox=(-10, -5, 30, 35), scale=1.35, output_size=112)
        self.assertEqual(crop.shape, (112, 112, 3))
        self.assertEqual(int(crop[56, 56, 0]), 200)
        self.assertEqual(int(crop[56, 56, 2]), 0)

    def test_kprpe_engine_with_flip_tta_averages_and_normalizes(self) -> None:
        aligner = _StubAligner()
        rec_model = _StubKprpeModel()
        engine = CVLfaceCompositeEngine(
            detector_app=_StubDetector(),
            aligner_model=aligner,
            rec_model=rec_model,
            device=torch.device("cpu"),
            use_flip_tta=True,
        )
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        faces = engine.get(frame)
        self.assertEqual(len(faces), 1)
        self.assertEqual(aligner.last_batch_size, 2)
        self.assertTrue(rec_model.received_keypoints)
        emb = faces[0].normed_embedding
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, places=5)
        self.assertAlmostEqual(float(emb[0]), float(emb[1]), places=5)

    def test_single_arg_model_without_tta(self) -> None:
        aligner = _StubAligner()
        rec_model = _StubSingleArgModel()
        engine = CVLfaceCompositeEngine(
            detector_app=_StubDetector(),
            aligner_model=aligner,
            rec_model=rec_model,
            device=torch.device("cpu"),
            use_flip_tta=False,
        )
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        faces = engine.get(frame)
        self.assertEqual(len(faces), 1)
        self.assertEqual(aligner.last_batch_size, 1)
        self.assertAlmostEqual(float(faces[0].normed_embedding[2]), 1.0, places=5)

    def test_varargs_wrapper_still_detects_kprpe_keypoints(self) -> None:
        aligner = _StubAligner()
        inner = _StubKprpeModel()
        wrapped = _StubVarargsWrapper(inner)
        engine = CVLfaceCompositeEngine(
            detector_app=_StubDetector(),
            aligner_model=aligner,
            rec_model=wrapped,
            device=torch.device("cpu"),
            use_flip_tta=False,
        )
        faces = engine.get(np.zeros((120, 120, 3), dtype=np.uint8))
        self.assertEqual(len(faces), 1)
        self.assertTrue(inner.received_keypoints)

    def test_rpe_index_forward_torch_matches_reference_indexing(self) -> None:
        torch.manual_seed(0)
        b, h, l_q, l_k, buckets = 2, 4, 5, 6, 7
        inp = torch.randn(b, h, l_q, buckets)
        idx = torch.randint(0, buckets, (l_q, l_k), dtype=torch.int32)
        out = _rpe_index_forward_torch(inp, idx)
        self.assertEqual(tuple(out.shape), (b, h, l_q, l_k))
        for bi in range(b):
            for hi in range(h):
                for i in range(l_q):
                    for j in range(l_k):
                        self.assertAlmostEqual(
                            float(out[bi, hi, i, j]),
                            float(inp[bi, hi, i, int(idx[i, j])]),
                            places=6,
                        )

    def test_combine_weighted_embeddings_matches_weighted_cosine(self) -> None:
        a1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        a2 = np.array([0.8, 0.6, 0.0], dtype=np.float32)  # dot(a1, a2) = 0.8
        b2 = np.array([0.0, 0.5, np.sqrt(0.75)], dtype=np.float32)  # dot(b1, b2) = 0.5

        e1 = combine_weighted_embeddings(a1, b1, weight_a=0.6)
        e2 = combine_weighted_embeddings(a2, b2, weight_a=0.6)
        self.assertEqual(e1.shape, (6,))
        self.assertAlmostEqual(float(np.linalg.norm(e1)), 1.0, places=5)
        expected = 0.6 * 0.8 + 0.4 * 0.5
        self.assertAlmostEqual(float(np.dot(e1, e2)), expected, places=5)

    def test_person_detector_filters_non_person_and_small_boxes(self) -> None:
        class _StubPersonModel(torch.nn.Module):
            def forward(self, _imgs):
                return [
                    {
                        "boxes": torch.tensor(
                            [
                                [10.0, 10.0, 90.0, 95.0],  # person, large, high score -> KEEP
                                [0.0, 0.0, 5.0, 5.0],  # person, too small -> DROP
                                [10.0, 10.0, 90.0, 95.0],  # chair (class 62) -> DROP
                                [10.0, 10.0, 90.0, 95.0],  # person, low score -> DROP
                            ]
                        ),
                        "labels": torch.tensor([1, 1, 62, 1]),
                        "scores": torch.tensor([0.92, 0.95, 0.99, 0.40]),
                    }
                ]

        det = TorchvisionPersonDetector(model=_StubPersonModel(), device=torch.device("cpu"), use_fp16=False)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        persons = det.detect(frame, min_score=0.65, min_area_ratio=0.02)
        self.assertEqual(len(persons), 1)
        self.assertAlmostEqual(persons[0].score, 0.92, places=2)

    def test_cache_model_id_reflects_backend_and_tta(self) -> None:
        c0 = AppConfig(recognition_backend="ensemble", use_flip_tta=True).validate()
        c1 = AppConfig(recognition_backend="cvlface", use_flip_tta=True).validate()
        c2 = AppConfig(recognition_backend="cvlface", use_flip_tta=False).validate()
        c3 = AppConfig(recognition_backend="insightface", model_name="antelopev2").validate()
        self.assertEqual(len({c0.cache_model_id(), c1.cache_model_id(), c2.cache_model_id(), c3.cache_model_id()}), 4)


if __name__ == "__main__":
    unittest.main()
