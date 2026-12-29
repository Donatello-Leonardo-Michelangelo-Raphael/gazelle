<p align="center"><img src="site/gazelle.png" width="300" alt="Gazelle logo: a gazelle wearing a glowing red visor"></p>

# Gazelle

**Concept Vision**

A Windows tray app that uses an ordinary webcam to estimate where on the screen you're looking, and shows a small
click-through circle there. You can also point with your eyes and click with a wink.

**[Try the simulated demo](https://gazelle-vision.vercel.app)**: it runs in the browser and doesn't use your camera.

## What it does

* **Hold Ctrl and wiggle the mouse** to start tracking. **Press Esc** to stop.
* **Eye mouse** (Ctrl+Shift+A while tracking): hold your gaze on a button, icon or link for half a second and the
  cursor latches onto it. **Wink left** to click, **wink right** to right-click, **blink twice quickly** to double-click.
* Knows when you're **not** looking at the screen. It hides the circle and shows an edge arrow instead.
* Notices things that spoil accuracy: hard light, a camera that moved, or a changed sitting position. A 15-second
  quick re-anchor corrects for them.

## What is and isn't in this repository

There is **no pre-trained personal model here**, on purpose. Tracking has two stages:

| Stage | What it does | Where it comes from |
|---|---|---|
| Gaze network | Face picture → gaze direction | Public networks, unmodified: MediaPipe, L2CS-Net or UniGaze. Downloaded on first use |
| Calibration model | Gaze direction → point on **your** screen | Trained on your PC in about 3½ minutes, from dots you look at |

A calibration only fits the person, camera and screen it was made with, and it contains personal data. So this project
shares the code that trains it, and you make your own.

## Install

You need Windows, Python 3.10 or newer, and a webcam. 1280×720 at 30 fps works best.

```powershell
git clone https://github.com/Donatello-Leonardo-Michelangelo-Raphael/gazelle
cd gazelle
python -m venv .venv
.venv\Scripts\pip install -e .
.venv\Scripts\python -m eyetracker           # the first run opens the setup wizard
```

For the more accurate NVIDIA engines (about 2.5 GB more):

```powershell
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip install -e .[deep]
```

| Engine | Needs | Weights licence |
|---|---|---|
| MediaPipe | CPU | Apache 2.0 |
| L2CS-Net (picked automatically with an NVIDIA GPU) | NVIDIA GPU | MIT |
| UniGaze (choose it in Settings; steadier when you move) | NVIDIA GPU | **Non-commercial use only** |

Expect webcam accuracy: good enough for large buttons and seeing which part of the screen you're reading, not for
single words. Even light from the front helps the most.

## Your privacy when you run it

Video is processed on your PC and isn't uploaded. The app only goes online to download the network weights.
It does save some files in `%APPDATA%\EyeTracker`:

* Your calibration profile, which includes eye and head measurements and a small grey picture of the room behind you.
* Clicks used to correct drift, and gaze logs if you turn logging on.

**Pictures of your face are not saved unless you ask for it.** If you turn on recordings in Settings, calibrations and
accuracy tests also save cropped face pictures there, for measuring accuracy offline. Settings has a button to delete
them all.

**Don't share that folder or attach it to an issue.** Only load profiles you made yourself: they are Python pickle
files, which can run code when opened.

## How it works

```mermaid
flowchart LR
    CAM(["Webcam"]) --> BK["Gaze network<br/>face → direction"] --> REG["Your calibration<br/>direction → x, y"]
    REG --> GATE{{"Looking at<br/>the screen?"}}
    GATE -->|"yes"| C["Circle"]
    GATE -->|"away"| A["Edge arrow"]
    GATE -->|"eyes closed"| N["Nothing"]
    C -.->|"eye mouse"| EM["Dwell to latch,<br/>wink to click"]
```

| Folder | Contents |
|---|---|
| `eyetracker/backends` | The three gaze engines |
| `eyetracker/calibration` | Calibration steps, quick re-anchor, measuring the webcam's position with a mirror |
| `eyetracker/model` | Personal gaze models, smoothing, blink guard, off-screen detection |
| `eyetracker/control` | Eye mouse: dwell, winks, finding clickable objects |
| `eyetracker/tools` | Offline accuracy benchmark |
| `site` | The demo page |

## Tests

```powershell
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\pytest                         # uses a synthetic person; no camera needed
```

## Licence

The code is under the [MIT licence](LICENSE). The networks keep their own licences; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This is a hobby project, not a medical or safety device.
