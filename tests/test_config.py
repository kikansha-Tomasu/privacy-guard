import json
import os
import tempfile
import unittest

from privacy_guard.config import AppConfig


class TestAppConfig(unittest.TestCase):
    def test_load_creates_default_file_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.json")
            cfg = AppConfig.load(cfg_path)
            self.assertTrue(os.path.exists(cfg_path))
            self.assertEqual(cfg.model_name, "antelopev2")
            self.assertAlmostEqual(cfg.similarity_threshold, 0.32)
            self.assertEqual(cfg.alert_confirm_frames, 2)

    def test_validate_clamps_out_of_range_values(self) -> None:
        cfg = AppConfig(
            similarity_threshold=2.0,
            min_det_score=-0.5,
            min_face_size_px=-10,
            process_every_n_frames=0,
            det_size=50,
            alert_confirm_frames=0,
            alert_hold_seconds=-5.0,
            save_cooldown_seconds=0.1,
            max_intruder_logs=-3,
        ).validate()

        self.assertEqual(cfg.similarity_threshold, 0.85)
        self.assertEqual(cfg.min_det_score, 0.10)
        self.assertEqual(cfg.min_face_size_px, 0)
        self.assertEqual(cfg.process_every_n_frames, 1)
        self.assertEqual(cfg.det_size, 160)
        self.assertEqual(cfg.alert_confirm_frames, 1)
        self.assertEqual(cfg.alert_hold_seconds, 0.0)
        self.assertEqual(cfg.save_cooldown_seconds, 0.5)
        self.assertEqual(cfg.max_intruder_logs, 0)

    def test_load_handles_corrupted_json_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "broken.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("{invalid json")
            cfg = AppConfig.load(cfg_path)
            self.assertAlmostEqual(cfg.similarity_threshold, 0.32)

    def test_save_and_reload_roundtrip_ignores_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "config.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "similarity_threshold": 0.42,
                        "alert_confirm_frames": 3,
                        "unknown_future_key": "ignored",
                    },
                    f,
                )
            loaded = AppConfig.load(cfg_path)
            self.assertAlmostEqual(loaded.similarity_threshold, 0.42)
            self.assertEqual(loaded.alert_confirm_frames, 3)

            loaded.alert_hold_seconds = 2.5
            loaded.save(cfg_path)
            reloaded = AppConfig.load(cfg_path)
            self.assertAlmostEqual(reloaded.alert_hold_seconds, 2.5)

    def test_strict_validation_for_color_bool_strings_and_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "edge.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write(
                    '{"alert_color": "not-a-color", "multi_monitor_alert": "false", '
                    '"similarity_threshold": NaN, "alert_confirm_frames": true}'
                )
            cfg = AppConfig.load(cfg_path)
            self.assertEqual(cfg.alert_color, "#C62828")
            self.assertFalse(cfg.multi_monitor_alert)
            self.assertAlmostEqual(cfg.similarity_threshold, 0.32)
            self.assertEqual(cfg.alert_confirm_frames, 2)


if __name__ == "__main__":
    unittest.main()
