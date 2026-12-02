from dataclasses import dataclass
import os
import tempfile
import unittest

import numpy as np

from privacy_guard.image_io import imwrite_unicode
from privacy_guard.recognizer import FaceRecognizer


@dataclass
class FakeFace:
    bbox: tuple[float, float, float, float]
    normed_embedding: np.ndarray
    det_score: float = 0.95


class FakeEngine:
    def __init__(self) -> None:
        self.calls = 0
        self.next_faces: list[FakeFace] = []

    def get(self, img: np.ndarray) -> list[FakeFace]:
        self.calls += 1
        if self.next_faces:
            return list(self.next_faces)
        # 画像の青チャンネル値から決定的な単位ベクトルを生成
        seed = int(img[0, 0, 0])
        vec = np.zeros(8, dtype=np.float32)
        vec[seed % 8] = 1.0
        return [FakeFace(bbox=(10, 10, 110, 110), normed_embedding=vec, det_score=0.95)]


class TestFaceRecognizer(unittest.TestCase):
    def test_differential_cache_skips_recomputation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            cache_path = os.path.join(tmp, "cache.npz")
            os.makedirs(owner_dir)

            img1 = np.full((120, 120, 3), (0, 0, 0), dtype=np.uint8)
            img2 = np.full((120, 120, 3), (1, 0, 0), dtype=np.uint8)
            imwrite_unicode(os.path.join(owner_dir, "owner1.jpg"), img1)
            imwrite_unicode(os.path.join(owner_dir, "owner2.jpg"), img2)

            engine1 = FakeEngine()
            rec1 = FaceRecognizer(engine=engine1)
            stats1 = rec1.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(stats1.newly_computed, 2)
            self.assertEqual(stats1.loaded_from_cache, 0)
            self.assertEqual(engine1.calls, 2)

            # 2回目はキャッシュからロードされ推論回数が0になること
            engine2 = FakeEngine()
            rec2 = FaceRecognizer(engine=engine2)
            stats2 = rec2.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(stats2.newly_computed, 0)
            self.assertEqual(stats2.loaded_from_cache, 2)
            self.assertEqual(engine2.calls, 0)

            # 1枚追加すると追加分だけ新規計算されること
            img3 = np.full((120, 120, 3), (2, 0, 0), dtype=np.uint8)
            imwrite_unicode(os.path.join(owner_dir, "owner3.jpg"), img3)
            stats3 = rec2.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(stats3.newly_computed, 1)
            self.assertEqual(stats3.loaded_from_cache, 2)
            self.assertEqual(rec2.owner_count, 3)

    def test_analyze_frame_filters_noise_and_detects_intruder(self) -> None:
        owner_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        stranger_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        engine = FakeEngine()
        rec = FaceRecognizer(engine=engine)
        rec._owner_matrix = owner_vec.reshape(1, -1)

        engine.next_faces = [
            # オーナー本人
            FakeFace(bbox=(10, 10, 110, 110), normed_embedding=owner_vec, det_score=0.92),
            # 低信頼度ノイズ（除外されるべき）
            FakeFace(bbox=(20, 20, 120, 120), normed_embedding=stranger_vec, det_score=0.30),
            # 極小ノイズ（除外されるべき）
            FakeFace(bbox=(0, 0, 20, 20), normed_embedding=stranger_vec, det_score=0.99),
        ]

        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        faces, eval_in = rec.analyze_frame(frame, similarity_threshold=0.35, min_det_score=0.5, min_face_size_px=40)
        self.assertEqual(len(faces), 1)
        self.assertTrue(faces[0].is_owner)
        self.assertFalse(eval_in.has_intruder)
        self.assertEqual(eval_in.face_count, 1)

        # 未登録の他人を追加すると検知されること
        engine.next_faces.append(
            FakeFace(bbox=(120, 20, 190, 90), normed_embedding=stranger_vec, det_score=0.88)
        )
        faces2, eval_in2 = rec.analyze_frame(frame, similarity_threshold=0.35, min_det_score=0.5, min_face_size_px=40)
        self.assertEqual(len(faces2), 2)
        self.assertTrue(eval_in2.has_intruder)
        self.assertEqual(eval_in2.face_count, 2)

    def test_register_face_from_frame_updates_memory_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            cache_path = os.path.join(tmp, "cache.npz")

            new_vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            engine = FakeEngine()
            engine.next_faces = [FakeFace(bbox=(10, 10, 100, 100), normed_embedding=new_vec, det_score=0.95)]

            rec = FaceRecognizer(engine=engine)
            frame = np.zeros((150, 150, 3), dtype=np.uint8)
            ok, _msg = rec.register_face_from_frame(frame, owner_dir=owner_dir, cache_path=cache_path)
            self.assertTrue(ok)
            self.assertEqual(rec.owner_count, 1)
            self.assertTrue(os.path.exists(cache_path))

            # 直後に同じ顔がオーナーとして認識されること
            faces, eval_in = rec.analyze_frame(frame, similarity_threshold=0.35)
            self.assertEqual(len(faces), 1)
            self.assertTrue(faces[0].is_owner)
            self.assertFalse(eval_in.has_intruder)

    def test_deleting_all_owner_images_clears_stale_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            cache_path = os.path.join(tmp, "cache.npz")
            os.makedirs(owner_dir)

            img_path = os.path.join(owner_dir, "owner1.jpg")
            imwrite_unicode(img_path, np.full((120, 120, 3), (0, 0, 0), dtype=np.uint8))

            rec = FaceRecognizer(engine=FakeEngine())
            rec.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(rec.owner_count, 1)

            os.remove(img_path)
            rec.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(rec.owner_count, 0)

            with np.load(cache_path, allow_pickle=False) as data:
                self.assertEqual(len(data["keys"]), 0)

    def test_nan_and_zero_embeddings_are_rejected_safely(self) -> None:
        engine = FakeEngine()
        rec = FaceRecognizer(engine=engine)
        rec._owner_matrix = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

        engine.next_faces = [
            FakeFace(bbox=(10, 10, 100, 100), normed_embedding=np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32)),
            FakeFace(bbox=(10, 10, 100, 100), normed_embedding=np.zeros(4, dtype=np.float32)),
        ]
        frame = np.zeros((150, 150, 3), dtype=np.uint8)
        faces, eval_in = rec.analyze_frame(frame, similarity_threshold=0.35)
        self.assertEqual(len(faces), 2)
        self.assertTrue(all(f.similarity == 0.0 and not f.is_owner for f in faces))
        self.assertTrue(eval_in.has_intruder)

    def test_switching_model_name_invalidates_and_rebuilds_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            owner_dir = os.path.join(tmp, "owner_faces")
            cache_path = os.path.join(tmp, "cache.npz")
            os.makedirs(owner_dir)
            imwrite_unicode(os.path.join(owner_dir, "owner1.jpg"), np.full((120, 120, 3), (0, 0, 0), dtype=np.uint8))

            rec_old = FaceRecognizer(engine=FakeEngine(), model_name="buffalo_l")
            stats_old = rec_old.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(stats_old.newly_computed, 1)

            engine_new = FakeEngine()
            rec_new = FaceRecognizer(engine=engine_new, model_name="antelopev2")
            stats_new = rec_new.load_owner_faces(owner_dir, cache_path=cache_path)
            self.assertEqual(stats_new.loaded_from_cache, 0)
            self.assertEqual(stats_new.newly_computed, 1)
            self.assertEqual(engine_new.calls, 1)

    def test_top_k_matching_and_hidden_person_alert(self) -> None:
        # オーナー3枚のうち、クエリと類似するものが1枚だけ (0.6) で残り2枚が 0.0 の場合、
        # Top-3ブレンド = 0.5*0.6 + 0.5*(0.6/3) = 0.40 になることを確認
        v0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        v1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        v2 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        query = np.array([0.6, 0.0, 0.0, 0.8], dtype=np.float32)

        engine = FakeEngine()
        engine.next_faces = [FakeFace(bbox=(10, 10, 100, 100), normed_embedding=query, det_score=0.95)]
        rec = FaceRecognizer(engine=engine)
        rec._owner_matrix = np.vstack([v0, v1, v2])

        frame = np.zeros((150, 150, 3), dtype=np.uint8)
        faces, eval_in = rec.analyze_frame(frame, similarity_threshold=0.32, match_top_k=2, person_count=2)
        self.assertEqual(len(faces), 1)
        # 上位2枚は [0.6, 0.0] -> 0.75 * 0.6 + 0.25 * 0.3 = 0.525
        expected_sim = 0.75 * 0.6 + 0.25 * (0.6 / 2.0)
        self.assertAlmostEqual(faces[0].similarity, float(expected_sim), places=4)
        self.assertTrue(faces[0].is_owner)
        # 顔はオーナー1人だけでも、背後に人体が2人検知されていれば警報対象になること
        self.assertEqual(eval_in.person_count, 2)
        self.assertIn("背後・複数人", eval_in.reason)


if __name__ == "__main__":
    unittest.main()
