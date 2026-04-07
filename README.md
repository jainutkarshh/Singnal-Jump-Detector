# Signal Jump Detector

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Detection-green)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)](https://opencv.org/)

A dashcam-based real-time traffic signal violation detection system using YOLOv8, Lucas-Kanade Optical Flow, and a 3-gate per-vehicle state machine.

## Demo Screenshot

![Demo Screenshot](docs/demo_screenshot.png)

Red box = violation | Yellow line = stop line | Orange line = buffer zone | Cyan box = number-plate region

## Table of Contents

- [How It Works](#how-it-works)
  - [System Architecture](#system-architecture)
  - [The 3-Gate Violation Logic](#the-3-gate-violation-logic)
  - [Lucas-Kanade Optical Flow](#lucas-kanade-optical-flow)
  - [Signal Smoother](#signal-smoother)
  - [Stop Zone](#stop-zone)
  - [Evidence Capture](#evidence-capture)
- [Installation](#installation)
- [Requirements](#requirements)
- [Usage](#usage)
- [Configuration / Tuning](#configuration--tuning)
- [Model Training](#model-training)
- [Known Limitations & Future Improvements](#known-limitations--future-improvements)
- [File Reference](#file-reference)
- [License](#license)
- [Author Note](#author-note)

## How It Works

### System Architecture

```
Dashcam Frame
    │
    ▼
┌─────────────┐
│  YOLOv8     │  ← detects vehicles (cls 0), red lights (cls 1),
│  .track()   │    green lights (cls 2)
└──────┬──────┘
       │
┌──────▼──────┐
│   Signal    │  ← smooths raw detections over 8-frame streak
│   Smoother  │    (prevents flicker false-positives)
└──────┬──────┘
       │
┌──────▼──────┐
│  LK Optical │  ← computes mean 2-D motion magnitude per vehicle
│  Flow       │    inside its bounding-box ROI
└──────┬──────┘
       │
┌──────▼──────────────────────────────────────────────┐
│  Per-Vehicle State Machine  (3-Gate Violation Logic) │
│                                                      │
│  Gate 0 → signal==RED  AND  centroid in stop zone    │
│  Gate 1 → LK magnitude < 1.8 for ≥ 20 frames        │
│           (confirmed stopped)                        │
│  Gate 2 → centroid drifts ≥ 40 px from locked pos   │
│           (confirmed jump)                           │
└──────┬──────────────────────────────────────────────┘
       │
┌──────▼──────┐
│  Evidence   │  ← saves annotated frame + plate crop
│  Capture    │
└─────────────┘
```

### The 3-Gate Violation Logic

A violation is triggered only when **all three gates fire sequentially** for a tracked vehicle:

**Gate 0: Red Light + Stop Zone Presence**

```python
gate_0 = (signal_state == 'red') and (vehicle_centroid_y in stop_zone)
```

The vehicle must be detected in a red signal state and its centroid must fall within the stop zone (explained below).

**Gate 1: Vehicle Confirmed Stopped**

```python
frames_with_lk_magnitude_below_threshold = 0
for frame in video_sequence:
    lk_magnitude = compute_optical_flow(vehicle_roi)
    if lk_magnitude < LK_STILL_THRESH:  # default: 1.8
        frames_with_lk_magnitude_below_threshold += 1
    else:
        frames_with_lk_magnitude_below_threshold = 0

gate_1 = (frames_with_lk_magnitude_below_threshold >= MIN_STILL_FRAMES)  # default: 20
```

Lucas-Kanade optical flow confirms the vehicle is stationary (negligible motion within its bounding box). This fires after 20+ consecutive frames of stillness.

**Gate 2: Centroid Displacement Confirmed Jump**

```python
if gate_1_fired:
    locked_position = vehicle_centroid_position
    
for frame in video_sequence:
    displacement = sqrt((centroid_x - locked_position_x)² + (centroid_y - locked_position_y)²)
    if displacement >= JUMP_PX:  # default: 40
        gate_2 = True
        VIOLATION_DETECTED()
        break
```

Once stopped (Gate 1), if the vehicle's centroid moves ≥40 pixels from its locked position, a jump is confirmed. A vehicle that remains stopped at the red light will never trigger Gate 2.

**Why Legal Stops Never Trigger a Violation:**

A vehicle lawfully waiting at the red light satisfies Gates 0 and 1 but Gate 2 never fires—the displacement stays 0 (or drifts < 40 px due to camera jitter). **Only vehicles that start moving forward cross the 40 px threshold and trigger a violation.**

### Lucas-Kanade Optical Flow

Lucas-Kanade (LK) optical flow computes per-pixel motion vectors by tracking feature point displacements across consecutive frames. Unlike bounding-box displacement (which is noisy due to YOLO detector jitter of ±4–6 pixels), LK flow captures **actual vehicle motion** at the pixel level.

The detector uses:
- `cv2.goodFeaturesToTrack()` to find trackable corner features inside the vehicle's bounding box
- `cv2.calcOpticalFlowPyrLK()` to compute motion vectors for those features across two frames
- Reshape from shape `(N, 1, 2)` → `(N, 2)` to extract (Δx, Δy) pairs
- Compute the magnitude for each point:

$$\text{magnitude} = \sqrt{\Delta x^2 + \Delta y^2}$$

- Average across all tracked points to get **mean_magnitude_per_frame**

A high LK magnitude indicates motion in the vehicle's visual content. A low magnitude (<1.8 px/frame) indicates the rear of the vehicle is not moving forward—confirming the vehicle is stopped.

### Signal Smoother

Raw YOLO detections flicker due to occlusion, angle changes, and detector jitter. The signal smoother applies a **streak-counter** to prevent false positives from single missed frames:

- **SIG_CONFIRM = 8** consecutive red detections → declare signal = RED
- **SIG_LOSE = 10** consecutive non-red frames → clear signal to NOT_RED
- **During occlusion** (no detection on that frame), both streak counters **hold their value**—the state does not flip

Example timeline of a flickering red signal:

```
Frame:    1  2  3  4  5  6  7  8  9  10 11 12
Detection R  R  ○  R  R  R  R  R  R  R  G  G
Red streak 1  2  2  3  4  5  6  7  8  9  0  0
State:    ○  ○  ○  ○  ○  ○  ○  ○  RED RED ○  ○
          (○ = detection missing; on frame 9 streak reaches 8 → RED declared)
```

### Stop Zone

The stop zone is a virtual band on the dashcam frame where vehicles are evaluated:

**Definition:**
- **Stop line Y** = `STOP_LINE_RATIO × frame_height` (default: 65%)
- **Buffer zone** = extends 40 px below the stop line (pushes evaluation slightly behind the actual line)
- **Zone bounds:** `[stop_line_y, buffer_line_y + 60]`

**Rule:** Only vehicles whose **centroid Y-coordinate** (not bounding-box edge y2) falls inside this band are evaluated. This avoids false positives from YOLO bounding-box jitter (±4–6 px on the y2 edge).

Visual representation of stop zone in a typical dashcam frame:

```
┌──────────────────────────────┐  ← frame top (y=0)
│                              │
│         [traffic light]      │
│                              │
│   ░░░░░░░░░░░░░░░░░░░░░░░░░░ ← stop line (y = 0.65 × frame_height)
│   ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ ← buffer (+40 px) and zone extent (+60 px)
│                              │
│   ████ vehicle ahead ████    │    • = centroid must be in zone
│       •                      │
│                              │
└──────────────────────────────┘  ← frame bottom
```

### Evidence Capture

When all three gates fire, two files are saved to the `evidence/` directory with a timestamp:

1. **signal_jump_TIMESTAMP.jpg** — Full annotated video frame
   - Bounding boxes drawn for all tracked vehicles
   - Red box around the violating vehicle
   - Yellow line marking the stop line
   - Orange band marking the buffer/evaluation zone

2. **signal_jump_TIMESTAMP_plate.jpg** — Cropped rear number plate region
   - Lower 30% of the violating vehicle's bounding box
   - Isolated image of the number plate for ANPR (Automatic Number Plate Recognition)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/signal_jump_detector_v2.git
   cd signal_jump_detector_v2
   ```

2. Create a Python virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   - **Linux / macOS:**
     ```bash
     source venv/bin/activate
     ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Place your custom-trained YOLOv8 model weights at:
   ```
   models/signal.pt
   ```

6. Place test dashcam footage at:
   ```
   tests/test_video1.mp4
   ```

## Requirements

```
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
```

## Usage

Run the detector:

```bash
python main.py
```

Console output during detection of a violation:

```
[INFO] Running...  Press Q to quit
ID 3 | lk=0.21 | still=20 | confirmed=True | signal=red | zone=True
[VIOLATION] ID 3 | LK=2.84 | displacement=47.3px | signal=red
[EVIDENCE] Full frame  → evidence/signal_jump_20260325_103744.jpg
[EVIDENCE] Plate crop  → evidence/signal_jump_20260325_103744_plate.jpg
```

Press **Q** on the video window to stop playback.

## Configuration / Tuning

| Constant | Default | Effect | When to change |
|----------|---------|--------|----------------|
| `STOP_LINE_RATIO` | 0.65 | Vertical position of the virtual stop line as a ratio of frame height | Your dashcam angle differs (e.g., higher/lower mounted) |
| `LINE_BUFFER` | 40 | Height (pixels) of the buffer zone below the stop line | Adjust if the stop zone region is too narrow or wide |
| `LK_STILL_THRESH` | 1.8 | Optical flow magnitude threshold below which a vehicle is "still" | Camera vibration is high (raise to 2.5), or sensitivity too high (lower) |
| `MIN_STILL_FRAMES` | 20 | Minimum consecutive frames of stillness (LK < threshold) to confirm stopped | Vehicles stopping very briefly; raise for stricter confirmation |
| `JUMP_PX` | 40 | Centroid displacement (pixels) to confirm a jump violation | More sensitive (lower to 30) or stricter (raise to 50) |
| `SIG_CONFIRM` | 8 | Red signal streak count to declare the light as RED | More flicker rejection (raise to 12) or faster response (lower to 6) |
| `SIG_LOSE` | 10 | Non-red streak count to clear the RED state | Slow light transitions (raise to 15) or faster clearing (lower to 8) |
| `VIOLATION_COOLDOWN` | 60 | Frames to skip after capturing a violation to prevent duplicate captures | Reduce repeat detections or allow faster re-triggering |

## Model Training

The `models/signal.pt` file must be a custom-trained YOLOv8 model with exactly **3 classes**:

- **Class 0:** vehicle (car, motorcycle, bus, truck — **rear view only**)
- **Class 1:** red_light
- **Class 2:** green_light

**Training Recommendations:**

- Use **YOLOv8n** (nano) for real-time inference on dashcam (≳30 FPS on CPU)
- Annotate dashcam footage from your region (Indian road scenarios recommended for this version)
- Use **Roboflow** for annotation platform and dataset augmentation:
  - 80 / 20 train / validation split
  - Augmentations: flip (horizontal), adjust brightness (±25%), rotation (±10°), blur
- Train for ≥100 epochs with augmentation enabled
- Monitor validation mAP@0.5 to avoid overfitting

## Known Limitations & Future Improvements

### Limitations

- Works best when **your own vehicle is also stopped at the signal**—if you are moving forward slowly, relative motion may be low and LK magnitude unreliable
- **Strong camera vibration** may cause LK magnitude to exceed the stillness threshold; raise `LK_STILL_THRESH` to 2.5 or use a more stable mount
- **Very fast jumpers** who accelerate within <20 frames may be missed; raise `MIN_STILL_FRAMES` threshold or lower optical flow sensitivity
- **Night-time performance** depends entirely on model training data and infrared lighting availability; ensure training set includes diverse lighting conditions
- **Occlusion and lane-changing vehicles** may confuse the tracker; YOLO tracking ID resets can cause false evaluation starts

### Future Improvements

- **ANPR (Automatic Number Plate Recognition):** Integrate Tesseract OCR or EasyOCR on plate crops to automatically extract and log registration numbers
- **GPU Acceleration:** Offload YOLOv8 inference to GPU; export for Raspberry Pi / Jetson Nano deployment (`device=0`)
- **Persistent Logging:** Store violations in a local **SQLite database** with timestamp, extracted plate text, and violation metadata
- **Perspective Transform:** Estimate vehicle speed using calibrated pixel-to-metre conversion and perspective geometry (requires camera intrinsics)
- **Multi-lane Detection:** Track violations across multiple lanes simultaneously; extend state machine for lane-specific signal interpretation

## File Reference

| File | Role |
|------|------|
| `main.py` | Entry point; handles video loop, frame visualization, and calls violation capture routine |
| `detectors/signal_jumping_detector.py` | Core detector class; integrates YOLO tracking, LK optical flow, signal smoother, and 3-gate state machine |
| `utils/tracker.py` | Extracts `(track_id, bbox, class_id)` tuples from YOLO results; thin wrapper for tracker output |
| `utils/evidence.py` | Saves annotated frame and plate crop images to `evidence/` directory with timestamps |
| `models/signal.pt` | Custom YOLOv8 weights; 3 classes (vehicle, red_light, green_light) trained on local dashcam data |

## License

MIT License

## Author Note

Built as a dashcam-based evidence collection tool for traffic signal violations in Indian road conditions (Nagpur, Maharashtra). Designed to avoid false positives on vehicles legally waiting at a red light by using a 3-gate state machine that distinguishes between stationary waiting and forward motion.
