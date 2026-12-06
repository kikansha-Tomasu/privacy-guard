# Privacy Guard（覗き見防止・侵入者検知セキュリティアプリ）

> [English README](README.md)

PC の Web カメラで画面前方を常時監視し、**未登録の人物**や**背後からの覗き見（複数人）**を検知した瞬間に全モニターへ警告オーバーレイを表示して画面を保護するローカル完結型セキュリティアプリケーションです。

## 主な機能

- **異種モデル・アンサンブル顔認識（1024次元）**
  - **CVLface `AdaFace ViT-Base (KPRPE / WebFace12M)`**（左右反転 TTA + GPU FP16）と **InsightFace `antelopev2` (`ArcFace ResNet100 / Glint360K`)** を統合。
  - `owner_faces/` の顔画像を差分キャッシュ（`owner_embeddings_cache.npz`）し、2回目以降は高速起動。
- **背後・見切れ対応の人体検知**
  - `Faster R-CNN ResNet50-FPN v2`（FP16 並列 GPU 推論）により、背後者の顔が隠れていても人体が2人以上検知された時点で警告。
  - 同一人物の入れ子・重複ボックスを自動統合して誤検知を抑制。
- **誤検知防止と実用的なセキュリティ補助**
  - デバウンス（連続検知回数）＆ヒステリシス（警報維持秒数）による画面チラつき防止。
  - オーナー連続性ガード（同位置での一時的な下向き・頬杖への耐性）。
  - 適応的 CLAHE 暗所・逆光補正、および写真・静止画なりすまし防止（ライブネス判定）。
- **マルチモニター警告オーバーレイ＆管理パネル**
  - 全モニターを覆う最前面警告画面（`Esc` で30秒一時停止、`P` で手動一時停止）。
  - 管理画面からワンクリックで「現在の顔をオーナー登録」「カメラプレビュー表示」「背後・人体検知 ON/OFF」「しきい値調整・保存」「侵入者ログ閲覧」が可能。
  - 侵入者スナップショット保存・`events.csv` 履歴記録・最大件数自動ローテーション。

## 使い方

1. `owner_faces/` フォルダにご自身の顔画像を数枚以上配置します（起動後に管理画面の「現在の顔をオーナー登録」ボタンから追加することもできます）。
2. `起動.bat` をダブルクリックして起動します（初回のみ仮想環境構築およびモデルダウンロードが行われます）。

### コマンドラインオプション

```bash
venv\Scripts\python.exe -m privacy_guard --help
```

- `--backend {ensemble,cvlface,insightface}`: 顔認識バックエンドの切替（既定: `ensemble`）
- `--no-tta`: 左右反転 TTA を無効化
- `--no-person-det`: 背後・人体検知を無効化
- `--no-minimize`: 起動時に管理画面・コンソールを最小化しない
- `--rebuild-cache`: オーナー顔キャッシュを強制再構築

## テスト実行

```bash
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## プライバシーとデータ管理

- `owner_faces/`、`intruder_log/`、`owner_embeddings_cache.npz` は `.gitignore` で除外されており、Git リポジトリには含まれません。
- すべての推論処理はローカル PC 上で完結します。
