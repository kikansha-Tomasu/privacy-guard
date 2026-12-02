import csv
import datetime
import os
import tempfile
import unittest

import numpy as np

from privacy_guard.image_io import (
    EVENTS_CSV_FILENAME,
    imread_unicode,
    imwrite_unicode,
    list_image_files,
    rotate_intruder_logs,
    save_intruder_snapshot,
)


class TestImageIO(unittest.TestCase):
    def test_unicode_path_read_write_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jp_dir = os.path.join(tmp, "日本語フォルダ")
            img_path = os.path.join(jp_dir, "テスト画像_顔.jpg")
            img = np.full((64, 96, 3), (30, 120, 200), dtype=np.uint8)

            self.assertTrue(imwrite_unicode(img_path, img))
            self.assertTrue(os.path.exists(img_path))

            loaded = imread_unicode(img_path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (64, 96, 3))

    def test_list_image_files_filters_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("b.JPG", "a.png", "c.txt", "d.webp", "e.csv"):
                with open(os.path.join(tmp, name), "wb") as f:
                    f.write(b"x")
            files = [os.path.basename(p) for p in list_image_files(tmp)]
            self.assertEqual(files, ["a.png", "b.JPG", "d.webp"])

    def test_rotate_intruder_logs_deletes_oldest_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 他のファイルは消されないことを確認
            other = os.path.join(tmp, "keep_me.jpg")
            csv_file = os.path.join(tmp, EVENTS_CSV_FILENAME)
            for p in (other, csv_file):
                with open(p, "w", encoding="utf-8") as f:
                    f.write("keep")

            created = []
            for i in range(5):
                p = os.path.join(tmp, f"intruder_20260101_00000{i}.jpg")
                with open(p, "wb") as f:
                    f.write(b"jpg")
                os.utime(p, (1000 + i, 1000 + i))
                created.append(p)

            deleted = rotate_intruder_logs(tmp, max_logs=3)
            self.assertEqual(deleted, 2)
            self.assertFalse(os.path.exists(created[0]))
            self.assertFalse(os.path.exists(created[1]))
            self.assertTrue(os.path.exists(created[2]))
            self.assertTrue(os.path.exists(created[3]))
            self.assertTrue(os.path.exists(created[4]))
            self.assertTrue(os.path.exists(other))
            self.assertTrue(os.path.exists(csv_file))

    def test_save_intruder_snapshot_writes_image_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            faces = [{"bbox": (10, 10, 80, 90), "similarity": 0.18, "is_owner": False}]
            ts = datetime.datetime(2026, 5, 1, 12, 34, 56, 789000)

            saved = save_intruder_snapshot(
                save_dir=tmp,
                frame=frame,
                faces_info=faces,
                reason="未登録の人物を検知",
                reason_ascii="UNKNOWN PERSON",
                max_logs=10,
                annotate=True,
                now=ts,
            )
            self.assertIsNotNone(saved)
            self.assertTrue(os.path.exists(saved))
            self.assertIn("intruder_20260501_123456_789.jpg", os.path.basename(saved))

            csv_path = os.path.join(tmp, EVENTS_CSV_FILENAME)
            with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[1][1], "未登録の人物を検知")
            self.assertEqual(rows[1][2], "1")
            self.assertEqual(rows[1][3], "0.1800")


if __name__ == "__main__":
    unittest.main()
