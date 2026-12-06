# Privacy Guard

> [日本語はこちら](README.ja.md)

Using the PC's webcam, this locally self-contained security application continuously monitors the area in front of the screen. The moment it detects an **unregistered person** or **snooping from behind by multiple people**, it displays a warning overlay across all monitors to protect the screen.

## Key Features

- **Heterogeneous-model ensemble face recognition (1024 dimensions)**
  - Integrates **CVLface `AdaFace ViT-Base (KPRPE / WebFace12M)`** (horizontal-flip TTA + GPU FP16) and **InsightFace `antelopev2` (`ArcFace ResNet100 / Glint360K`)**.
  - Incrementally caches face images from `owner_faces/` in `owner_embeddings_cache.npz`, enabling faster startup after the initial run.
- **Back-side and partial-view person detection**
  - Uses `Faster R-CNN ResNet50-FPN v2` (FP16 parallel GPU inference) to issue a warning when two or more people are detected, even if the person behind you is not facing the camera.
  - Automatically merges nested or overlapping boxes for the same person to reduce false detections.
- **False-detection prevention and practical security assistance**
  - Prevents screen flickering with debouncing (consecutive detection count) and hysteresis (alarm hold duration).
  - Uses an owner continuity guard to tolerate temporary head-down or hand-on-cheek poses in the same position.
  - Applies adaptive CLAHE correction for low-light and backlit scenes, plus photo or static-image spoof prevention through liveness detection.
- **Multi-monitor warning overlay and management panel**
  - Displays a topmost warning screen across all monitors (`Esc` pauses it for 30 seconds; `P` pauses it manually).
  - The management panel enables one-click actions for registering the current face as the owner, showing the camera preview, toggling back-side/person detection, adjusting and saving thresholds, and viewing the intruder log.
  - Saves intruder snapshots, records history in `events.csv`, and automatically rotates the log when it reaches the maximum item count.

## Usage

1. Place several photos of your face in the `owner_faces/` folder. You can also add a photo after startup by using the "Register Current Face as Owner" button in the management panel.
2. Double-click `起動.bat` to start the application. On the first run only, it creates the virtual environment and downloads the models.

### Command-Line Options

```bash
venv\Scripts\python.exe -m privacy_guard --help
```

- `--backend {ensemble,cvlface,insightface}`: Select the face-recognition backend (default: `ensemble`)
- `--no-tta`: Disable horizontal-flip TTA
- `--no-person-det`: Disable back-side/person detection
- `--no-minimize`: Do not minimize the management panel or console at startup
- `--rebuild-cache`: Force a rebuild of the owner-face cache

## Running Tests

```bash
venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Privacy and Data Management

- `owner_faces/`, `intruder_log/`, and `owner_embeddings_cache.npz` are excluded by `.gitignore` and are not included in the Git repository.
- All inference processing is completed locally on the PC.
