# Finger Counting (YOLOv8-Nano + KaggleHub + OpenCV)

Lightweight, **CPU-only**, low-RAM finger counting: detects a hand and classifies how many fingers
are raised (`1, 2, 3, 4, 5`) using a fine-tuned **YOLOv8n** (nano) model.

```text
finger-counting/
├── notebooks/
│   └── training.ipynb      # download -> inspect -> convert -> train -> validate -> test -> webcam notes
├── src/
│   ├── train.py             # CLI training script
│   ├── predict.py           # single-image inference
│   ├── webcam.py            # live webcam inference
│   └── utils.py             # config + dataset discovery/conversion
├── models/                  # trained weights land here (models/finger_counting/weights/best.pt)
├── data/                    # prepared YOLO dataset lands here (git-ignored)
├── pyproject.toml
├── uv.lock
├── README.md
└── .gitignore
```

## Dataset

**Kaggle dataset:** [`abdullahmujahidali/hand-gesture-recongition-yolo-v3`](https://www.kaggle.com/datasets/abdullahmujahidali/hand-gesture-recongition-yolo-v3)
("Hand Gesture Recongition Yolo V3") — a small hand-image dataset already labeled in Darknet/YOLO
format for the symbols `1, 2, 3, 4, 5`. This is the simplest reliable option because:

- It's already an **object-detection** dataset (image + YOLO `.txt` bounding box per hand), not a
  plain classification dataset — so it maps directly onto YOLO training with no synthetic
  bounding-box generation.
- Each class **is** the finger count (`1`–`5`), so "finger counting" reduces to "which class did
  the detector fire" — no extra counting/geometry logic needed.
- It's small, so it trains fast on CPU.

The dataset is downloaded automatically via `kagglehub` — **you do not need to download anything
manually**. Because raw Kaggle exports vary slightly in folder layout, `src/utils.py` scans the
downloaded folder, pairs up images with their `.txt` labels, reads (or falls back to) the class
names, and converts everything into the standard Ultralytics layout
(`data/finger_counting/{images,labels}/{train,val}` + `data.yaml`). This conversion step is
idempotent — it's skipped automatically if it already ran.

> If Kaggle ever changes/removes this dataset, swap `DATASET_SLUG` in `src/train.py` (and the
> notebook) for any other YOLO-format hand-gesture dataset with 5 finger-count classes — the
> conversion code in `utils.py` will still work as long as it's image + YOLO `.txt` pairs.

## 1. Install `uv`

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify:
```bash
uv --version
```

## 2. Set up the project environment

From the `finger-counting/` folder:

```bash
uv sync
```

This creates `.venv/` and installs `ultralytics`, `opencv-python`, `kagglehub`, `pyyaml`, `numpy`
(CPU-only PyTorch will be pulled in automatically by `ultralytics`).

To also run the Jupyter notebook (adds `notebook`, `ipykernel`, `matplotlib`):

```bash
uv sync --extra notebook
```

## 3. Kaggle authentication (only needed once)

`kagglehub` needs Kaggle credentials to download datasets:

1. Create a free account at https://www.kaggle.com
2. Go to **Account Settings → API → Create New Token** — this downloads `kaggle.json`
3. Place it at:
   - **Windows:** `C:\Users\<you>\.kaggle\kaggle.json`
   - **macOS/Linux:** `~/.kaggle/kaggle.json`

If no token is found, `kagglehub` will instead open a browser window to authenticate
interactively the first time you run the download — either approach works.

## 4. Train

```bash
uv run python src/train.py
```

Optional overrides (already CPU/low-RAM by default: `imgsz=416, batch=8, epochs=30, workers=0`):
```bash
uv run python src/train.py --epochs 20 --imgsz 320 --batch 4
```

Or run the full pipeline (download → inspect → convert → train → validate → test) interactively:
```bash
uv run jupyter notebook notebooks/training.ipynb
```

Trained weights are saved to `models/finger_counting/weights/best.pt`.

## 5. Predict on an image

```bash
uv run python src/predict.py --source path/to/image.jpg --show
```

## 6. Live webcam

```bash
uv run python src/webcam.py
```

Opens your default webcam, draws bounding boxes, shows `Fingers: N` on screen, exits on `q`.

## Troubleshooting

- **`kagglehub` download fails / 401 error** — your `kaggle.json` is missing or invalid; redo step 3,
  or delete `~/.kaggle/kaggle.json` and let it use the interactive browser login instead.
- **Training is slow / uses too much RAM** — lower `--imgsz` to `320`, lower `--batch` to `4`, close
  other applications, or reduce `--epochs`.
- **Webcam window doesn't open on Windows** — the script already uses `cv2.CAP_DSHOW`; if it still
  fails, check no other app (Zoom/Teams) is holding the camera, or try `--camera 1` for a secondary
  device.
- **`No such device` / black webcam frame** — grant camera permission to your terminal/Python in
  Windows **Settings → Privacy → Camera**.
- **`FileNotFoundError: Weights not found`** — run `src/train.py` first, or pass `--weights` pointing
  at your actual `best.pt` path.
- **Low accuracy** — this reference dataset is small; increase `--epochs`, or add more/varied hand
  images to `data/finger_counting/images/train` (and matching labels) before retraining.
- **`ultralytics` install pulls a large PyTorch wheel** — expected; it's the only way to run YOLO.
  It still runs fine on CPU-only machines, just budget a few minutes for the first `uv sync`.
