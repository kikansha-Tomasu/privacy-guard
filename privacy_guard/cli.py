"""Privacy Guard（覗き見防止・侵入者検知セキュリティアプリ）CLI・起動ロジック。"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from .camera import CameraMonitorWorker
from .config import AppConfig, DEFAULT_CONFIG_FILENAME
from .person_detector import load_person_detector
from .recognizer import FaceRecognizer, load_recognition_engine
from .ui import PrivacyGuardApp


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Privacy Guard - 覗き見防止・侵入者検知アプリ")
    parser.add_argument(
        "--config",
        default=None,
        help=f"設定JSONファイルのパス（既定: プロジェクト直下の {DEFAULT_CONFIG_FILENAME}）",
    )
    parser.add_argument(
        "--backend",
        choices=("ensemble", "cvlface", "insightface"),
        default=None,
        help="顔認識バックエンド（既定: ensemble = CVLface ViT-Base + antelopev2 R100 統合）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="使用するInsightFaceモデルパック名（既定: antelopev2。他に buffalo_l, buffalo_m, buffalo_s 等）",
    )
    parser.add_argument(
        "--no-tta",
        action="store_true",
        help="CVLface 推論時の左右反転 TTA を無効化する",
    )
    parser.add_argument(
        "--no-person-det",
        action="store_true",
        help="背後・見切れ検知用の人体検出モデルを無効化する",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="使用するカメラ番号（config.json の camera_index を上書き）",
    )
    parser.add_argument(
        "--no-minimize",
        action="store_true",
        help="起動時に管理ウィンドウ・コンソールを最小化しない",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="オーナー顔のキャッシュを強制的に再構築する",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="詳細ログを出力する",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, base_dir: str | None = None) -> int:
    args = parse_args(argv)
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    root_dir = base_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    config_path = args.config or os.path.join(root_dir, DEFAULT_CONFIG_FILENAME)
    config = AppConfig.load(config_path)

    if args.backend:
        config.recognition_backend = args.backend
    if args.model:
        config.model_name = args.model.strip()
    if args.no_tta:
        config.use_flip_tta = False
    if args.no_person_det:
        config.enable_person_detection = False
    config.validate()

    if args.camera is not None:
        config.camera_index = max(0, args.camera)

    owner_dir = config.resolve_path(root_dir, config.owner_faces_dir)
    intruder_dir = config.resolve_path(root_dir, config.intruder_save_dir)
    cache_path = config.resolve_path(root_dir, config.cache_file)
    os.makedirs(owner_dir, exist_ok=True)
    os.makedirs(intruder_dir, exist_ok=True)

    print(
        f"=== Privacy Guard (覗き見防止セキュリティ / バックエンド: {config.recognition_backend} / "
        f"検出: {config.model_name} / 人体検知: {'ON' if config.enable_person_detection else 'OFF'}) 起動中 ==="
    )
    engine = load_recognition_engine(config=config, status_callback=print)
    recognizer = FaceRecognizer(engine=engine, model_name=config.cache_model_id())

    person_detector = None
    if config.enable_person_detection:
        person_detector = load_person_detector(
            model_name=config.person_model,
            use_fp16=config.use_fp16,
            status_callback=print,
        )

    stats = recognizer.load_owner_faces(
        owner_dir=owner_dir,
        cache_path=cache_path,
        force_rebuild=args.rebuild_cache,
        owner_outlier_min_sim=config.owner_outlier_min_sim,
        progress_callback=print,
    )
    print(
        f"オーナー顔登録完了: 有効 {stats.total_embeddings}枚 "
        f"(キャッシュ: {stats.loaded_from_cache}, 新規: {stats.newly_computed}, "
        f"失敗: {stats.failed_files}, 外れ値除外: {stats.outliers_removed})"
    )

    if recognizer.owner_count == 0:
        logger.warning(
            "登録されたオーナー顔が見つかりません。管理画面の「現在の顔をオーナー登録」ボタンから登録するか、"
            "%s に顔画像を配置してください。",
            owner_dir,
        )

    worker = CameraMonitorWorker(
        config=config,
        recognizer=recognizer,
        base_dir=root_dir,
        person_detector=person_detector,
    )
    app = PrivacyGuardApp(
        config=config,
        config_path=config_path,
        base_dir=root_dir,
        worker=worker,
        minimize_on_start=False if args.no_minimize else config.minimize_on_start,
    )
    app.run()
    return 0


def run_cli() -> None:
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
    except Exception:
        import traceback

        print("\n【エラーが発生しました】")
        traceback.print_exc()
        if sys.stdin and sys.stdin.isatty() and not os.environ.get("PRIVACY_GUARD_FROM_BAT"):
            print("\nEnterキーを押すと終了します...")
            input()
        sys.exit(1)
