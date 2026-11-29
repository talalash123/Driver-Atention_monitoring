# Driver Attention and Drowsiness Monitor

A real-time computer vision system for monitoring driver attention, detecting fatigue and distraction behaviors, and generating audio-visual alerts with synchronized session recording. The pipeline fuses a custom-trained YOLOv8 object detector with MediaPipe 3D head-pose estimation, vertical facial landmark geometry, temporal sliding-window smoothing, and automated audio-video session export.

---

## Overview

Single-frame object detectors frequently suffer from flickering predictions, false positives under variable cabin lighting, and missed detections when a driver tilts their head downward or turns away from the camera. This system addresses those limitations through a multi-stage inference and decision pipeline:

- **Custom Multi-Class Detection:** Fine-tuned YOLOv8 (`best.pt`) identifies seven distinct driver states in real time across varying head angles and lighting conditions.
- **3D Head-Pose and Facial Geometry Fusion:** MediaPipe Face Mesh computes 3D Euler angles (pitch and yaw) via Perspective-n-Point (`solvePnP`) alongside vertical eye-nose-chin landmark ratios to detect downward head drops and side turns even when bounding-box confidence fluctuates.
- **Temporal Filtering and Streak Logic:** Frame-level predictions pass through a sliding-window history buffer and consecutive-frame risk counters before triggering warnings.
- **Telemetry Interface and Synchronized Export:** A 1280x720 dark-mode OpenCV dashboard displays live detections, facial landmarks, 3D pose telemetry, risk streak meters, and event logs while exporting a playback-synced MP4 session with baked-in alert tones.

---

## System Architecture

```text
+-------------------+      +-----------------------+      +-----------------------------+
| Video Input       | ---> | YOLOv8 Inference      | ---> | Class-Specific Filtering    |
| (Webcam / Video)  |      | (best.pt, 640x640)    |      | & Agnostic NMS              |
+-------------------+      +-----------------------+      +-----------------------------+
         |                                                               |
         v                                                               v
+-------------------+      +-----------------------+      +-----------------------------+
| MediaPipe Face    | ---> | PnP Pitch/Yaw &       | ---> | Pose + Detection Fusion     |
| Mesh (468 pts)    |      | Landmark Drop Ratio   |      | (head drop / distracted)    |
+-------------------+      +-----------------------+      +-----------------------------+
                                                                         |
                                                                         v
+-------------------+      +-----------------------+      +-----------------------------+
| Synchronized MP4  | <--- | 1280x720 Telemetry UI | <--- | Temporal Sliding Window &   |
| + WAV/FFmpeg Mux  |      | & Async Audio Alarm   |      | Consecutive Streak Counter  |
+-------------------+      +-----------------------+      +-----------------------------+
```

---

## Key Features

- **Seven-Class Driver State Monitoring:** Simultaneously detects `awake`, `distracted`, `drowsy`, `head drop`, `phone`, `smoking`, and `yawn` using per-class confidence thresholds and agnostic non-maximum suppression (`AGNOSTIC_NMS = True`).
- **Hybrid Head-Drop Detection:** Combines 3D PnP head pitch angle (`HEAD_PITCH_DROP_DEG`) with the vertical distance ratio between eye-to-nose and nose-to-chin landmarks (`HEAD_DROP_RATIO_THRESH`) to catch downward head nods reliably.
- **Side-Turn and Face-Loss Handling:** Classifies off-axis head rotations (`HEAD_YAW_SIDE_DEG`) as distracted and raises a `FACE LOST` alert if driver tracking disappears for `NO_FACE_ALERT_FRAMES` consecutive frames.
- **Temporal Stability:** Uses a rolling buffer (`HISTORY_WINDOW = 5`) and class-specific persistence thresholds (`ALERT_CONSEC_FRAMES = 7`) to eliminate single-frame false alarms while keeping high-priority states (smoking, head drop) responsive.
- **Non-Blocking Acoustic Alerts:** Dispatches audio warnings on a background daemon thread with cooldown throttling (`ALARM_COOLDOWN_SEC = 1.35`) so video inference frame rate remains smooth.
- **Real-Time Telemetry Dashboard:** Renders live FPS, recording status, head pose angles, risk streak progress bar, per-class activation states, and timestamped recent alert logs.
- **Frame-Rate Synchronized Session Recording:** Measures true elapsed session FPS upon exit, re-synchronizes video playback speed, synthesizes a matching WAV beep track at exact alert timestamps, and muxes audio and video via FFmpeg.

---

## Model Training and Evaluation

The custom detector (`best.pt`) was trained using the Ultralytics YOLOv8 framework on a multi-class driver behavior dataset covering fatigue, distraction, and in-cabin risk states.

| Metric / Parameter | Value |
|---|---|
| Architecture | YOLOv8 |
| Input Resolution | 640 x 640 |
| Number of Classes | 7 |
| Training Epochs | 20 |
| Validation mAP50 | 81.2% |
| Inference NMS Mode | Agnostic NMS (`IOU_THRESHOLD = 0.45`) |

---

## Detection Classes and Thresholds

| Class | Category | Confidence Threshold | Fusion and Alert Logic |
|---|---|---|---|
| `awake` | Attentive | 0.34 | Cleared automatically if head pose enters HEAD DOWN or SIDE TURN |
| `drowsy` | Risk | 0.22 | Smoothed over 5 frames; triggers alert after 7 consecutive frames |
| `head drop` | Risk | 0.16 | Reinforced by PnP pitch >= 14 deg or vertical landmark ratio >= 1.32; triggers after 5 consecutive frames |
| `distracted` | Risk | 0.20 | Reinforced by PnP absolute yaw >= 26 deg (SIDE TURN); triggers after 7 consecutive frames |
| `yawn` | Risk | 0.22 | Smoothed over 5 frames; triggers alert after 7 consecutive frames |
| `phone` | Risk | 0.18 | Smoothed over 5 frames; triggers alert after 7 consecutive frames |
| `smoking` | Risk | 0.12 | Fast-response smoothing (1 hit in window); triggers alert after 5 consecutive frames |

---

## Dashboard Interface Breakdown

The custom 1280 x 720 OpenCV interface is organized into three primary regions:

### Top Header Bar
Displays the system title, active `REC` indicator when session recording is enabled, live inference FPS, current alarm state (`ALARM: ON` or `ALARM: MUTED`), and keyboard shortcut hints.

### Left Camera Viewport
Renders the mirrored webcam feed (or video input) fitted cleanly to aspect ratio, overlaid with color-coded bounding boxes, confidence tags, six 3D PnP facial anchor points, and a high-visibility top warning banner during active alerts.

### Right Telemetry Sidebar
- **Primary Status Card:** Displays `DRIVER ATTENTIVE`, `RISK / MONITORING`, `ALERT TRIGGERED`, or `NO FACE DETECTED` with color-coded borders.
- **Head Pose Telemetry:** Live readout of pose state (`FRONTAL`, `HEAD DOWN`, `SIDE TURN`, `NO FACE`), Pitch (P), Yaw (Y), and vertical drop ratio (R).
- **Risk Streak Meter:** Progress bar tracking consecutive risk frames against the alert trigger threshold.
- **Driver States List:** Per-class status rows indicating active detections in the current smoothed window.
- **Recent Alerts Log:** Timestamped history of the latest triggered warnings.
- **Session Footer:** Total processed frames, total alert frames, MediaPipe status, and smoking confidence threshold.

---

## Project Structure

```text
Driver-Attention_monitoring/
├── monitor.py          # Main inference, pose fusion, dashboard UI, and A/V export pipeline
├── best.pt             # Custom-trained YOLOv8 weights (81.2% mAP50, 7 classes)
├── README.md           # Project documentation
└── .gitignore          # Excludes cache, virtual environments, and temporary media files
```

---

## Prerequisites and Installation

### System Requirements

- **Python:** Python 3.9 or higher
- **Input Source:** Webcam or local MP4/AVI video file for inference
- **FFmpeg (Optional):** Required for muxing synthesized alert beeps into the recorded MP4 output

### Clone the Repository

```bash
git clone https://github.com/talalash123/Driver-Atention_monitoring.git
cd Driver-Atention_monitoring
```

### Install Python Dependencies

```bash
pip install ultralytics opencv-python numpy mediapipe
```

### Install FFmpeg (Windows, Optional)

```powershell
winget install Gyan.FFmpeg
```

Restart your terminal after installation so `ffmpeg` is available on the system PATH.

---

## Configuration Reference

All runtime parameters are defined at the top of `monitor.py` for direct tuning:

| Parameter | Default Value | Description |
|---|---|---|
| `MODEL_PATH` | `"best.pt"` | Path to the trained YOLOv8 weights file |
| `SOURCE` | `0` | Camera index (0 for default webcam) or path to a video file |
| `IMG_SIZE` | `640` | Input resolution passed to YOLOv8 inference |
| `DEFAULT_CONF` | `0.22` | Fallback confidence threshold for unlisted classes |
| `IOU_THRESHOLD` | `0.45` | IoU threshold for non-maximum suppression |
| `AGNOSTIC_NMS` | `True` | Prevents cross-class suppression when multiple states co-occur |
| `HEAD_PITCH_DROP_DEG` | `14.0` | Downward pitch threshold (degrees) for head-drop detection |
| `HEAD_DROP_RATIO_THRESH` | `1.32` | Eye-nose to nose-chin vertical ratio threshold for head-drop detection |
| `HEAD_YAW_SIDE_DEG` | `26.0` | Left/right yaw threshold (degrees) for side distraction |
| `NO_FACE_ALERT_FRAMES` | `10` | Consecutive frames without face detection before raising FACE LOST |
| `HISTORY_WINDOW` | `5` | Number of recent frames retained in the temporal smoothing buffer |
| `MIN_HITS_IN_WINDOW` | `2` | Minimum detections within `HISTORY_WINDOW` required to confirm a state |
| `ALERT_CONSEC_FRAMES` | `7` | Consecutive smoothed risk frames required to trigger an alert |
| `ENABLE_ALARM` | `True` | Enables acoustic warning beeps on alert triggers |
| `ALARM_COOLDOWN_SEC` | `1.35` | Minimum interval (seconds) between consecutive alarm beeps |
| `ALARM_FREQ_HZ` | `1550` | Frequency (Hz) of the alert tone |
| `ALARM_DURATION_MS` | `320` | Duration (milliseconds) of each alert beep |
| `BAKE_AUDIO_INTO_VIDEO` | `True` | Synthesizes alert beeps and muxes them into the final MP4 |
| `SHOW_PREVIEW` | `True` | Displays the live OpenCV dashboard window |
| `SAVE_OUTPUT` | `True` | Enables recording of the 1280x720 dashboard session |
| `AUTO_TIMESTAMP_OUTPUT` | `False` | Appends a timestamp to output filenames instead of overwriting |
| `OUTPUT_PATH` | `"output.mp4"` | Destination filename for the recorded session |

---

## Usage and Runtime Controls

Ensure `best.pt` is placed in the same directory as `monitor.py`, then start the application:

```bash
python monitor.py
```

To run inference on a pre-recorded video instead of a live webcam, update `SOURCE` in `monitor.py`:

```python
SOURCE = "sample_driving.mp4"
```

### Keyboard Controls

| Key | Action |
|---|---|
| `Q` | Stop monitoring, finalize the session recording, and exit cleanly |
| `M` | Toggle live audio alarm mute/unmute during execution |

---

## Audio-Video Recording Pipeline

Because OpenCV `VideoWriter` captures only raw video frames and does not record system speaker output, `monitor.py` executes a three-stage post-processing pipeline when `SAVE_OUTPUT = True`:

1. **Elapsed FPS Re-Synchronization:** Records frames to a temporary video file during execution, calculates the true average frame rate (`recorded_frames / total_elapsed`) upon exit, and re-encodes the video stream so playback speed matches real-world elapsed time.
2. **Timestamped Beep Synthesis:** Logs the exact elapsed timestamp of every triggered alarm and generates a 44.1 kHz mono WAV file (`*_alarm.wav`) containing 1550 Hz sine-wave tones with smooth fade-in and fade-out envelopes at each alert timestamp.
3. **FFmpeg Audio-Video Muxing:** Merges the synchronized video stream and synthesized WAV audio track into `output.mp4` (AAC, 128 kbps) and removes temporary files. If `ffmpeg` is not installed on the system, the standalone WAV track is saved alongside the video file.

---

## Troubleshooting

- **Camera fails to open (`Error: Could not open video source '0'`):** Verify that no other application (Zoom, Teams, browser tab) is locking the webcam, or change `SOURCE` to `1` if using an external USB camera.
- **Recorded video has no sound:** Confirm that `ffmpeg` is installed and accessible via `ffmpeg -version` in your terminal. Without FFmpeg, audio is saved separately as `output_alarm.wav`.
- **MediaPipe status shows `MP Pose: OFF`:** Reinstall or upgrade MediaPipe (`pip install --upgrade mediapipe`) in your active Python environment so `mp.solutions.face_mesh` is available.
- **False alerts or missed detections under low light:** Adjust per-class thresholds in `CLASS_CONF` or tune `HEAD_PITCH_DROP_DEG` and `HEAD_YAW_SIDE_DEG` to match your camera mounting angle.

---

## Author

**Talal Ashraf**
