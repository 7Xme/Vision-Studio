# Vision Studio

Two apps that work together as a small, self-hosted computer-vision studio:

1. **Vision Streamer (Android)** — turns a phone into a low-latency MJPEG IP camera and shows the URLs to paste into the desktop app.
2. **Vision Studio (Windows)** — captures frames, labels them in YOLO format, trains / exports an ONNX model locally, then runs live inference on the stream with spoken narration.

No cloud services, no accounts, no telemetry. Everything runs on the local network.

```
 ┌─────────────────────┐        MJPEG over HTTP        ┌──────────────────────────────────────┐
 │  Android phone      │  http://192.168.x.x:8080/stream │  Windows studio (PySide6)            │
 │  CameraX + Compose  │ ─────────────────────────────▶ │  Capture → Label → Train → Narrate   │
 │  MjpegServer        │ ◀───── /snapshot.jpg ───────── │  OpenCV · ONNX Runtime · pyttsx3     │
 └─────────────────────┘                                └──────────────────────────────────────┘
```

---

## Repository layout

```
Vision Studio/
├── android-streamer/            Android IP-camera app (Kotlin, Compose, CameraX)
│   ├── app/src/main/java/com/visionstudio/streamer/
│   │   ├── MainActivity.kt        permissions, lifecycle, screen-on
│   │   ├── camera/                CameraX preview binding + bitmap/JPEG helpers
│   │   ├── stream/                FrameHub, JPEG encoder, MJPEG HTTP server, network info
│   │   └── ui/                    Compose screen and dark studio theme
│   └── gradlew / gradlew.bat      Gradle 8.14 wrapper (AGP 8.13.1, Kotlin 2.3)
│
├── windows-studio/               Desktop studio (Python 3.13, PySide6)
│   ├── run_studio.py             Entry point:  py run_studio.py
│   ├── run_studio.bat            Double-click launcher for Windows
│   ├── requirements.txt          Core runtime dependencies
│   ├── requirements-dev.txt      pytest/pyflakes/onnx for development
│   ├── requirements-training.txt Optional Ultralytics/PyTorch stack
│   ├── visionstudio/
│   │   ├── app.py                 QApplication bootstrap, logging, crash handler
│   │   ├── core/                  geometry, YOLO labels, scenes, project storage, config
│   │   ├── streaming/             MJPEG client (no OpenCV VideoCapture), webcam, folder
│   │   ├── inference/             ONNX detector, YOLO decode/NMS, demo model generator
│   │   ├── training/              subprocess training/export worker + job orchestration
│   │   ├── narration/             cooldown/debounce engine + pyttsx3 speaker thread
│   │   └── ui/                    Qt widgets, annotation canvas, four tabs
│   ├── tools/make_demo_model.py   Build a synthetic ONNX detector for testing
│   ├── tools/smoke_ui.py          End-to-end UI + inference smoke check
│   └── tests/                     pytest suite (52 tests, no external network)
│
└── README.md
```

The layering is deliberate: `core/`, `streaming/`, `inference/`, `training/` and
`narration/` contain **no Qt imports**, so they can be reused or tested headlessly.
Only `visionstudio/ui/` and `app.py` know about PySide6.

---

# Part 1 — Android IP camera

## Requirements

- Android 8.0+ (API 26), a rear or front camera
- JDK 17+ to build (JDK 21 is fine)
- Android SDK with platform 36 and build-tools 36.1.0 (Android Studio installs these)
- Phone and PC on the **same Wi-Fi network**

## Build and install

```powershell
cd android-streamer
.\gradlew.bat assembleDebug
adb install -r app\build\outputs\apk\debug\app-debug.apk
```

Or open `android-streamer/` in Android Studio and press Run. The SDK location is
read from `local.properties` (already pointing at the default Windows SDK path) or
from the `ANDROID_HOME` environment variable.

## Using the app

1. Launch **Vision Streamer** and allow camera access.
2. Pick a quality (480p / 720p / 1080p) and frame rate (5–30 fps).
3. Press **Start streaming**. The header chip turns green and the client count updates
   as viewers connect.
4. Copy the **MJPEG stream** URL — it looks like `http://192.168.1.23:8080/stream`.
5. Paste it into **Capture & Stream → Android IP camera (MJPEG)** in the studio.

The stream stops when the app goes to the background. Keep the screen open while
streaming (the app holds a screen-on flag, so it stays awake).

## HTTP endpoints

| Path | Response |
| --- | --- |
| `/stream` | `multipart/x-mixed-replace` MJPEG (also `/stream.mjpg`, `/video`) |
| `/snapshot.jpg` | Newest frame as a single JPEG |
| `/status.json` | `{"streaming":true,"clients":1,"fps":12.0,"width":1280,"height":720,"sequence":42,"port":8080}` |
| `/` | Built-in dark HTML viewer (opens in any browser) |

If port 8080 is busy the app automatically tries 8081–8089 and shows the port it
actually bound. The stream URL always reflects the real port, so re-copy it after
starting.

## How it works

- `ImageAnalysis` (CameraX) produces RGBA frames; the analyzer throttles to the chosen
  frame rate and hands each accepted frame to a **single-thread JPEG encoder**.
- `FrameHub` keeps only the **newest** JPEG and wakes waiting HTTP clients. A slow client
  can therefore never build a backlog of stale frames.
- `MjpegServer` is a hand-written `ServerSocket` server: one accept thread, one thread
  per client (clients are closed after 15 s without frames).
- Resolution is requested through CameraX `ResolutionSelector`; the UI shows both the
  requested camera size and the size actually encoded.

---

# Part 2 — Windows studio

## Requirements

- Windows 10/11, Python 3.10+ (tested with 3.13)
- No GPU required; ONNX Runtime uses CPU by default
- Training tab needs the optional PyTorch/Ultralytics stack

## Install

```powershell
cd windows-studio
py -m pip install -r requirements.txt

# Optional, only for local training / ONNX export:
py -m pip install -r requirements-training.txt
```

`opencv-python-headless` is used on purpose — the app renders video through Qt, not
OpenCV windows, so the smaller headless wheel is enough.

## Run

```powershell
cd windows-studio
py run_studio.py
```

(equivalent: `py -m visionstudio`). Logs are written to
`%APPDATA%\VisionStudio\logs\visionstudio.log`; unhandled exceptions show a dialog and
are recorded there instead of crashing silently.

## Workflow

### 1. Capture & Stream

Create a project (**New project**) with a name, folder and initial classes
(`object, face` by default). Then choose a source:

| Source | When to use it |
| --- | --- |
| Android IP camera (MJPEG) | Live phone camera, paste `http://phone:8080/stream` |
| Webcam | A USB/built-in camera on the PC |
| Image folder | Replay a folder of images |

The right-hand card shows connection state, resolution and measured FPS. **Capture frame**
saves the current view into `images/`. **Auto-capture** grabs a frame immediately and
then one *new* frame every interval (changing the interval applies live), and **Burst**
saves N consecutive frames. All of it stops safely if the stream drops or the project
closes. Bad URLs, unreachable phones and missing folders surface as
clear error messages instead of hanging the UI.

### 2. Labeling

- Draw boxes by dragging on the image, drag inside to move, drag edges/handles to
  resize, `Delete` to remove the selection.
- Click a class in the list or press `1`…`9` to choose the active class.
- `A` / `D` navigate images; `Ctrl+S` saves immediately.
- Boxes are stored as normalized YOLO `class cx cy w h` in `labels/<image>.txt`, written
  atomically. `classes.txt` is kept in sync with the class editor.

### 3. Training & ONNX export

- The tab shows dataset statistics and refuses to train with zero labeled images.
- **Prepare dataset** re-exports `dataset/` (train/val split, `data.yaml`, copied
  `classes.txt`) and every subsequent training run re-prepares it, so labels are never
  stale.
- Training runs in a **subprocess** (`visionstudio.training.worker`) so the UI stays
  responsive; JSON event lines drive the epoch progress bar, mAP tiles and log console.
- On completion the best weights are copied into `models/` and exported to ONNX
  automatically (unless you untick the box). You can also export any `.pt` manually.
- Without the optional stack the tab explains exactly what to install and keeps working
  as a dataset inspector.

### 4. Live inference + narration

- Load a `.onnx` model (the last one is remembered). The model card reports input size,
  output count and class names from ONNX metadata when present.
- Pick the same MJPEG/webcam/folder source, set confidence and NMS IoU, then
  **Start inference**. Detections are drawn on the live view with class name and score.
- Narration speaks a scene summary (“I see 2 persons and a cup.”) or the label list,
  with a **label cooldown** (per-label) and a **minimum interval** (between any two
  utterances), plus a global mute. Duplicate consecutive scenes are not repeated.
- Speech runs on its own thread; if pyttsx3 or a voice is missing, the studio still runs
  and the narration card says why.

## Project folder format

```
MyProject/
├── project.json          name, classes, timestamps
├── classes.txt           one class per line (Ultralytics compatible)
├── images/               captured/imported frames
├── labels/               YOLO txt, one per labeled image
├── dataset/              regenerated on demand: images/train|val, labels/train|val, data.yaml
├── runs/                 Ultralytics training runs
└── models/               best.pt snapshots and exported .onnx files
```

## Demo model (no training required)

To try the inference and narration tabs immediately:

```powershell
cd windows-studio
py -m pip install onnx          # only needed to *generate* the model
py tools\make_demo_model.py --out demo\demo_detector.onnx
```

The generated model is a real ONNX graph with a YOLO-style raw output, so the whole
pipeline (letterbox → ONNX Runtime → decode → NMS → narration) is exercised. Load
`demo\demo_detector.onnx` in the Live Inference tab.

## Tests

```powershell
cd windows-studio
py -m pip install -r requirements-dev.txt
py -m pytest -q
```

Covers YOLO label round-trips, dataset split/export, MJPEG parsing across chunk
boundaries, a real local MJPEG HTTP server, letterboxing, raw and NMS-included output
decoding, class-aware NMS, narration cooldown/scene logic, training command building,
capture-tab auto-capture behaviour and the end-to-end demo model (52 tests).

An offscreen UI smoke test renders all four tabs and runs real inference against the
demo model:

```powershell
py tools\smoke_ui.py
```

---

## Troubleshooting

**The studio cannot connect to the phone**
- Confirm both devices are on the same Wi-Fi (guest networks and client isolation block
  peer traffic).
- Allow port 8080 (or the port shown in the app) through Windows Firewall when prompted.
- Open `http://<phone-ip>:8080/status.json` in a PC browser first; if that fails, the
  problem is the network, not the studio.

**“Model classes differ from project classes”**
That warning means the `.onnx` metadata names do not match `classes.txt`. Detections
still render, but labels may be wrong — retrain with the current project or load a
model trained on the same classes.

**Training tab says the stack is missing**
Install `requirements-training.txt`. PyTorch wheels are large; CPU-only is fine for
small datasets and low epoch counts.

**No voice output**
Windows needs at least one SAPI voice. Check *Settings → Time & language → Speech*.
The narration log still lists what would have been spoken.

**The stream freezes after a while**
The Android app stops streaming when backgrounded by design. Bring it to the front and
press Start again; the studio's MJPEG client reconnects with backoff automatically.

---

## Design notes

- **No OpenCV `VideoCapture` for MJPEG.** The custom client finds JPEG SOI/EOI markers,
  decodes with OpenCV, reports reconnect attempts, and never blocks the UI thread.
- **Only the newest frame matters.** Both the Android hub and the desktop sources keep a
  single latest frame, so a slow model or slow network drops frames instead of lagging
  behind reality.
- **Failures are visible.** Missing models, empty datasets, denied permissions, busy
  ports and missing TTS voices all produce specific messages.
- **Light and modular dependencies.** Core studio needs PySide6, NumPy, OpenCV-headless,
  ONNX Runtime, requests, Pillow and pyttsx3. Training is opt-in.
