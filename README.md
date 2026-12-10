# Veggie Ninja AR

A Fruit Ninja-style augmented reality game played with your webcam. MediaPipe tracks your index fingertip, and swiping through the air slices flying vegetables while you dodge the bombs.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-computer%20vision-5C3EE8)
![MediaPipe](https://img.shields.io/badge/MediaPipe-hand%20tracking-0097A7)

## Features

- Real-time index-fingertip tracking with MediaPipe Hand Landmarker (landmark 8)
- Glowing, fading blade trail that intensifies with swipe speed
- Hand-drawn vegetables rendered with clean OpenCV shapes: tomatoes, carrots, cucumbers, and eggplants
- Black bombs with a lit fuse that spawn alongside the vegetables
- Realistic gravity, arcs, spin, and bottom-of-screen spawning
- Vegetables split into two spinning, falling halves when sliced
- Score, combo multipliers, splash particles, and floating score pop-ups
- Three strikes: slice a bomb or miss three vegetables and it is game over
- Restart instantly with a key press, plus a session best score

## Requirements

- Python 3.10 or newer (tested with Python 3.15)
- A webcam
- The dependencies listed in `requirements.txt`

## Setup

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The first run downloads the MediaPipe `hand_landmarker.task` model automatically. You can also download it manually from the [MediaPipe model page](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) and place it next to `main.py`.

## Run

```bash
python main.py
```

On Windows you can also double-click `launch_veggie.bat`, which uses the project virtual environment when available.

A window titled **Veggie Ninja AR** opens with your mirrored webcam feed. On Windows the game opens camera index `0` with DirectShow, while macOS and Linux use the standard `cv2.VideoCapture(0)` backend. If camera index `0` fails or returns a blank white frame, it automatically falls back to index `1`.

## Controls

| Action | Effect |
| --- | --- |
| Swipe index finger | Slice vegetables |
| `R` / `Space` | Restart after game over |
| `Esc` / `Q` | Quit |

## How It Works

1. Each camera frame is mirrored and passed to the MediaPipe Hand Landmarker running in video mode.
2. Landmark 8 (the index fingertip) is smoothed and converted to screen coordinates.
3. Fast fingertip motion activates the blade and builds a glowing, time-faded trail.
4. Each vegetable and bomb is a physics body with velocity, gravity, and rotation.
5. A swipe segment is tested against each body's radius. A hit splits vegetables into two pre-rendered halves, spawns particles, and awards points.
6. Slicing a bomb or letting three vegetables fall off-screen ends the run.

## Project Structure

```text
veggie-ninja-ar/
├── main.py               # Game logic, rendering, and hand tracking
├── requirements.txt      # Python dependencies
├── .gitignore            # Python and environment ignores
├── README.md             # This file
└── hand_landmarker.task  # Auto-downloaded model (ignored by git)
```

## Troubleshooting

- **Camera does not open**: close other apps using the webcam and confirm camera permissions are enabled. The game requests camera index `0` with the DirectShow backend on Windows, then falls back to the default backend.
- **Hand not detected**: keep your hand well lit and clearly inside the frame. Hold it about 40-80 cm from the camera.
- **Low frame rate**: lower your camera resolution or close other GPU/CPU-heavy applications. The game scales physics and UI with frame size.
- **Model download fails**: download `hand_landmarker.task` manually and place it in the project folder.
