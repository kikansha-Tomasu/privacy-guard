import os
import tempfile
import unittest

import numpy as np

from privacy_guard.image_io import imwrite_unicode
from privacy_guard.liveness import LivenessChecker
from privacy_guard.person_detector import DetectedPerson, deduplicate_person_boxes
from privacy_guard.preprocess import enhance_low_light_frame
from privacy_guard.recognizer import FaceRecognizer
from tests.test_recognizer import FakeEngine, FakeFace


class TestAdvancedFeatures(unittest.TestCase):
    def test_low_light_enhancement_skips_bright_and_boosts_dark(self) -> None:
        rng = np.random.default_rng(42)
        bright = rng.integers(80, 220, size=(100, 100, 3), dtype=np.uint8)
        out_b, enhanced_b = enhance_low_light_frame(bright)
        self.assertFalse(enhanced_b)
        self.assertIs(out_b, bright)

        dark = rng.integers(5, 35, size=(100, 100, 3), dtype=np.uint8)
        out_d, enhanced_d = enhance_low_light_frame(dark)
        self.assertTrue(enhanced_d)
        self.assertGreater(float(np.mean(out_d)), float(np.mean(dark)))

    def test_liveness_detects_static_photo_and_allows_moving_face(self) -> None:
        rng = np.random.default_rng(7)
        checker = LivenessChecker(history_size=6, static_diff_threshold=0.5, min_static_frames=4)
        base = rng.integers(30, 220, size=(120, 120, 3), dtype=np.uint8)
        bbox = (10, 10, 110, 110)

        # 微小な動きがある実人物は live=True
        for _ in range(6):
            noisy = np.clip(base.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(np.uint8)
            res = checker.evaluate(noisy, bbox)
            self.assertTrue(res.is_live)

        # 完全静止画像を連続入力すると spoof (is_live=False)
        checker.reset()
        last_res = None
        for _ in range(6):
            last_res = checker.evaluate(base, bbox)
        self.assertIsNotNone(last_res)
        self.assertFalse(last_res.is_live)
        self.assertIn("静止画", last_res.reason)

    def test_liveness_detects_flat_monochrome_texture(self) -> None:
        checker = LivenessChecker()
        flat = np.full((120, 120, 3), 128, dtype=np.uint8)
        res = checker.evaluate(flat, (10, 10, 110, 110))
        self.assertFalse(res.is_live)
        self.assertIn("低テクスチャ", res.reason)

    def test_owner_outlier_filtering_removes_bad_sample_and_keeps_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            os.makedirs(owner_dir)
            # 3枚は同一クラスタ (dim0=1), 1枚は完全に無関係な外れ値 (dim1=1)
            for idx, seed in enumerate([0, 0, 0, 1]):
                imwrite_unicode(
                    os.path.join(owner_dir, f"img_{idx}.png"),
                    np.full((120, 120, 3), (seed, 0, 0), dtype=np.uint8),
                )

            rec = FaceRecognizer(engine=FakeEngine())
            stats = rec.load_owner_faces(owner_dir, owner_outlier_min_sim=0.50)
            self.assertEqual(stats.outliers_removed, 1)
            self.assertEqual(stats.total_embeddings, 3)
            self.assertEqual(rec.owner_count, 3)

            # 外れ値ベクトルをクエリにしてもオーナー誤許可されないこと
            engine = rec._engine
            outlier_vec = np.zeros(8, dtype=np.float32)
            outlier_vec[1] = 1.0
            engine.next_faces = [FakeFace(bbox=(10, 10, 100, 100), normed_embedding=outlier_vec, det_score=0.95)]
            faces, eval_in = rec.analyze_frame(np.zeros((150, 150, 3), dtype=np.uint8), similarity_threshold=0.32)
            self.assertFalse(faces[0].is_owner)
            self.assertTrue(eval_in.has_intruder)

    def test_owner_outlier_filtering_preserves_valid_subcluster(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            os.makedirs(owner_dir)
            # メイン3枚 (dim0), マスク等の正規サブクラスタ2枚 (dim1), 完全孤立ゴミ1枚 (dim2)
            for idx, seed in enumerate([0, 0, 0, 1, 1, 2]):
                imwrite_unicode(
                    os.path.join(owner_dir, f"img_{idx}.png"),
                    np.full((120, 120, 3), (seed, 0, 0), dtype=np.uint8),
                )

            rec = FaceRecognizer(engine=FakeEngine())
            stats = rec.load_owner_faces(owner_dir, owner_outlier_min_sim=0.50)
            self.assertEqual(stats.outliers_removed, 1)
            self.assertEqual(stats.total_embeddings, 5)

    def test_deduplicate_person_boxes_merges_nested_and_keeps_distinct(self) -> None:
        persons = [
            DetectedPerson(bbox=(100.0, 50.0, 400.0, 480.0), score=0.96),  # 全身
            DetectedPerson(bbox=(140.0, 60.0, 340.0, 260.0), score=0.88),  # 全身の内側の上半身（二重検出）
            DetectedPerson(bbox=(450.0, 80.0, 620.0, 450.0), score=0.91),  # 隣の別の人
        ]
        merged = deduplicate_person_boxes(persons)
        self.assertEqual(len(merged), 2)
        self.assertAlmostEqual(merged[0].score, 0.96)
        self.assertAlmostEqual(merged[1].score, 0.91)


if __name__ == "__main__":
    unittest.main()
