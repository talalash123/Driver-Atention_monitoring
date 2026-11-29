from collections import deque
from datetime import datetime
import os
import shutil
import struct
import subprocess
import threading
import time
import wave
import cv2
import numpy as np
from ultralytics import YOLO

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
except Exception:
    HAS_MEDIAPIPE = False

# ==================== CONFIGURATION ====================
MODEL_PATH = "best.pt"
SOURCE = 0                  # 0 for webcam, or "test.mp4" for video file
IMG_SIZE = 640

DEFAULT_CONF = 0.22
IOU_THRESHOLD = 0.45
AGNOSTIC_NMS = True

# Class-specific confidence overrides (lower = more sensitive)
CLASS_CONF = {
    "awake": 0.34,
    "drowsy": 0.22,
    "head drop": 0.16,
    "distracted": 0.20,
    "yawn": 0.22,
    "phone": 0.18,
    "smoking": 0.12,
}

# Head pose & head-drop thresholds
HEAD_PITCH_DROP_DEG = 14.0      # Pitch magnitude threshold for downward head tilt
HEAD_DROP_RATIO_THRESH = 1.32   # Nose-to-chin vs eye-to-nose vertical ratio when looking down
HEAD_YAW_SIDE_DEG = 26.0        # Left/right turn threshold for side view
NO_FACE_ALERT_FRAMES = 10       # Frames without face before raising alert

# Temporal smoothing & alert sensitivity
HISTORY_WINDOW = 5
MIN_HITS_IN_WINDOW = 2
ALERT_CONSEC_FRAMES = 7

# Alarm settings
ENABLE_ALARM = True
ALARM_COOLDOWN_SEC = 1.35
ALARM_FREQ_HZ = 1550
ALARM_DURATION_MS = 320
BAKE_AUDIO_INTO_VIDEO = True    # Mixes recorded beeps into final output video when ffmpeg is available

# UI & Video output settings
SHOW_PREVIEW = True
SAVE_OUTPUT = True              # Saves recorded dashboard video when stopped
AUTO_TIMESTAMP_OUTPUT = False   # True = creates new file per run; False = overwrites output.mp4
OUTPUT_PATH = "output.mp4"
WINDOW_NAME = "Driver Attention Monitor"

CANVAS_W = 1280
CANVAS_H = 720
PANEL_W = 380

RISK_CLASSES = {"drowsy", "head drop", "distracted", "yawn", "phone", "smoking"}
ALL_CLASSES = ["awake", "distracted", "drowsy", "head drop", "phone", "smoking", "yawn"]


def play_alarm_async(freq=ALARM_FREQ_HZ, duration=ALARM_DURATION_MS):
    def _worker():
        if HAS_WINSOUND:
            try:
                winsound.Beep(freq, duration)
            except RuntimeError:
                pass
        else:
            print("\a", end="", flush=True)

    threading.Thread(target=_worker, daemon=True).start()


def render_alarm_wav(wav_path, duration_sec, alarm_timestamps, freq=ALARM_FREQ_HZ, beep_ms=ALARM_DURATION_MS, sample_rate=44100):
    """
    Generates a WAV audio track matching the recorded session duration with
    sine-wave beeps placed at each triggered alert timestamp.
    """
    total_samples = max(int(duration_sec * sample_rate), sample_rate)
    audio = np.zeros(total_samples, dtype=np.float32)

    beep_samples = max(int((beep_ms / 1000.0) * sample_rate), 1)
    fade_samples = min(int(0.012 * sample_rate), beep_samples // 4)

    t_beep = np.arange(beep_samples, dtype=np.float32) / sample_rate
    tone = 0.45 * np.sin(2.0 * np.pi * freq * t_beep)

    if fade_samples > 0:
        fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
        tone[:fade_samples] *= fade_in
        tone[-fade_samples:] *= fade_out

    for ts in alarm_timestamps:
        start_idx = int(max(ts, 0.0) * sample_rate)
        if start_idx >= total_samples:
            continue
        end_idx = min(start_idx + beep_samples, total_samples)
        seg_len = end_idx - start_idx
        audio[start_idx:end_idx] = np.clip(audio[start_idx:end_idx] + tone[:seg_len], -1.0, 1.0)

    pcm16 = (audio * 32767.0).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(pcm16)}h", *pcm16))

    return wav_path


def mux_video_and_audio(video_path, wav_path, final_output_path):
    """
    Merges video_path and wav_path into final_output_path using ffmpeg.
    Returns final path if successful, otherwise returns video_path.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return video_path, False

    root, _ = os.path.splitext(final_output_path)
    merged_path = f"{root}_av_tmp.mp4"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", video_path,
        "-i", wav_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "128k",
        "-shortest",
        merged_path,
    ]

    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode == 0 and os.path.exists(merged_path) and os.path.getsize(merged_path) > 0:
            if os.path.abspath(video_path) != os.path.abspath(merged_path):
                try:
                    if os.path.exists(final_output_path):
                        os.remove(final_output_path)
                except OSError:
                    pass
                shutil.move(merged_path, final_output_path)
                try:
                    if os.path.exists(video_path) and os.path.abspath(video_path) != os.path.abspath(final_output_path):
                        os.remove(video_path)
                except OSError:
                    pass
                return final_output_path, True
            return merged_path, True
    except OSError:
        pass

    return video_path, False


def resolve_output_path(base_path, auto_timestamp):
    if not auto_timestamp:
        return base_path
    root, ext = os.path.splitext(base_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{root}_{stamp}{ext or '.mp4'}"


def create_video_writer(output_path, width, height, fps):
    fps = float(np.clip(fps, 8.0, 60.0))
    w = width - (width % 2)
    h = height - (height % 2)

    root, ext = os.path.splitext(output_path)
    ext_lower = ext.lower()

    if ext_lower == ".mp4":
        candidates = [(output_path, "mp4v"), (f"{root}.avi", "XVID"), (f"{root}.avi", "MJPG")]
    else:
        candidates = [(output_path, "XVID"), (output_path, "MJPG"), (f"{root}.mp4", "mp4v")]

    for target_file, codec in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(target_file, fourcc, fps, (w, h))
        if writer.isOpened():
            return writer, (w, h), target_file
        writer.release()

    return None, (w, h), output_path


def remux_video_to_actual_fps(temp_path, final_path, actual_fps):
    """
    Re-writes recorded frames at the true measured FPS so playback speed
    matches real-world time instead of looking slow or fast-forwarded.
    """
    actual_fps = float(np.clip(actual_fps, 8.0, 60.0))
    cap_in = cv2.VideoCapture(temp_path)
    if not cap_in.isOpened():
        return temp_path

    w = int(cap_in.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_in.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap_in.release()
        return temp_path

    root, ext = os.path.splitext(final_path)
    if ext.lower() == ".mp4":
        out_candidates = [(final_path, "mp4v"), (f"{root}_synced.avi", "XVID")]
    else:
        out_candidates = [(final_path, "XVID"), (f"{root}_synced.mp4", "mp4v")]

    writer_out = None
    chosen_out = None
    for cand_path, codec in out_candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        wr = cv2.VideoWriter(cand_path, fourcc, actual_fps, (w, h))
        if wr.isOpened():
            writer_out = wr
            chosen_out = cand_path
            break
        wr.release()

    if writer_out is None:
        cap_in.release()
        return temp_path

    copied = 0
    while True:
        ok, f = cap_in.read()
        if not ok:
            break
        writer_out.write(f)
        copied += 1

    cap_in.release()
    writer_out.release()

    if copied > 0 and chosen_out and os.path.exists(chosen_out):
        try:
            if os.path.abspath(temp_path) != os.path.abspath(chosen_out) and os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        return chosen_out

    return temp_path


def init_face_mesh():
    if not HAS_MEDIAPIPE:
        return None
    try:
        return mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.40,
            min_tracking_confidence=0.40,
        )
    except Exception:
        return None


def estimate_head_pose_and_landmarks(frame, face_mesh):
    info = {
        "has_mesh_face": False,
        "pitch_deg": None,
        "yaw_deg": None,
        "drop_ratio": None,
        "pose_state": "NO FACE",
        "landmarks_px": [],
    }
    if face_mesh is None:
        return info

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(rgb)
    if not res.multi_face_landmarks:
        return info

    lm = res.multi_face_landmarks[0].landmark
    model_points = np.array([
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -63.6, -12.5),      # Chin (152)
        (-43.3, 32.7, -26.0),     # Left eye corner (33)
        (43.3, 32.7, -26.0),      # Right eye corner (263)
        (-28.9, -28.9, -24.1),    # Left mouth corner (61)
        (28.9, -28.9, -24.1),     # Right mouth corner (291)
    ], dtype=np.float64)

    image_points = np.array([
        (lm[1].x * w, lm[1].y * h),
        (lm[152].x * w, lm[152].y * h),
        (lm[33].x * w, lm[33].y * h),
        (lm[263].x * w, lm[263].y * h),
        (lm[61].x * w, lm[61].y * h),
        (lm[291].x * w, lm[291].y * h),
    ], dtype=np.float64)

    focal_length = w
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )

    pitch_deg = None
    yaw_deg = None
    if success:
        rmat, _ = cv2.Rodrigues(rvec)
        proj_matrix = np.hstack((rmat, np.zeros((3, 1))))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
        raw_pitch = float(euler_angles[0][0])
        raw_yaw = float(euler_angles[1][0])

        if raw_pitch > 90:
            raw_pitch -= 180
        elif raw_pitch < -90:
            raw_pitch += 180

        pitch_deg = raw_pitch
        yaw_deg = raw_yaw

    eye_mid_y = 0.5 * (lm[33].y + lm[263].y) * h
    nose_y = lm[1].y * h
    chin_y = lm[152].y * h
    upper_dist = max(abs(nose_y - eye_mid_y), 4.0)
    lower_dist = max(abs(chin_y - nose_y), 1.0)
    drop_ratio = upper_dist / lower_dist

    is_head_down = False
    if pitch_deg is not None and abs(pitch_deg) >= HEAD_PITCH_DROP_DEG:
        if pitch_deg >= HEAD_PITCH_DROP_DEG or drop_ratio >= HEAD_DROP_RATIO_THRESH:
            is_head_down = True
    if drop_ratio >= HEAD_DROP_RATIO_THRESH:
        is_head_down = True

    is_side_turn = yaw_deg is not None and abs(yaw_deg) >= HEAD_YAW_SIDE_DEG

    if is_head_down:
        pose_state = "HEAD DOWN"
    elif is_side_turn:
        pose_state = "SIDE TURN"
    else:
        pose_state = "FRONTAL"

    pts = [(int(px), int(py)) for px, py in image_points]
    info.update({
        "has_mesh_face": True,
        "pitch_deg": pitch_deg,
        "yaw_deg": yaw_deg,
        "drop_ratio": drop_ratio,
        "pose_state": pose_state,
        "landmarks_px": pts,
    })
    return info


def get_box_color(label, is_alert):
    if is_alert and label in RISK_CLASSES:
        return (60, 60, 245)
    if label in RISK_CLASSES:
        return (40, 165, 255)
    if label == "awake":
        return (90, 210, 110)
    return (220, 180, 70)


def parse_detections(results, class_names):
    boxes_to_draw = []
    raw_present = set()
    counts = {cls: 0 for cls in ALL_CLASSES}

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = class_names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            min_conf = CLASS_CONF.get(label, DEFAULT_CONF)

            if conf < min_conf:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            raw_present.add(label)
            if label in counts:
                counts[label] += 1
            boxes_to_draw.append((x1, y1, x2, y2, label, conf))

    return boxes_to_draw, raw_present, counts


def fuse_pose_with_detections(raw_present, pose_info):
    fused = set(raw_present)
    pose_state = pose_info.get("pose_state", "NO FACE")

    if pose_state == "HEAD DOWN":
        fused.add("head drop")
        fused.discard("awake")
    elif pose_state == "SIDE TURN":
        fused.add("distracted")
        fused.discard("awake")

    return fused


def smooth_detections(fused_present, history):
    history.append(fused_present)
    smoothed = set()

    for cls_name in ALL_CLASSES:
        hits = sum(1 for frame_set in history if cls_name in frame_set)
        needed = 1 if cls_name in {"smoking", "head drop"} else MIN_HITS_IN_WINDOW
        if hits >= needed:
            smoothed.add(cls_name)

    return smoothed


def evaluate_alerts_and_streaks(
    smoothed_present,
    boxes_to_draw,
    pose_info,
    risk_streaks,
    no_face_streak,
    alert_consec_frames
):
    active_alerts = []
    max_streak = 0

    for risk_cls in RISK_CLASSES:
        if risk_cls in smoothed_present:
            risk_streaks[risk_cls] += 1
            if risk_streaks[risk_cls] > max_streak:
                max_streak = risk_streaks[risk_cls]
            target_frames = max(4, alert_consec_frames - 2) if risk_cls in {"smoking", "head drop"} else alert_consec_frames
            if risk_streaks[risk_cls] >= target_frames:
                active_alerts.append(risk_cls.upper())
        else:
            risk_streaks[risk_cls] = 0

    has_any_detection = len(boxes_to_draw) > 0 or pose_info.get("has_mesh_face", False)
    if not has_any_detection:
        no_face_streak += 1
        if no_face_streak > max_streak:
            max_streak = no_face_streak
        if no_face_streak >= NO_FACE_ALERT_FRAMES:
            active_alerts.append("FACE LOST")
    else:
        no_face_streak = 0

    return active_alerts, len(active_alerts) > 0, max_streak, no_face_streak


def draw_overlays_on_frame(frame, boxes_to_draw, pose_info, alert_triggered):
    for x1, y1, x2, y2, label, conf in boxes_to_draw:
        color = get_box_color(label, alert_triggered)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        tag = f"{label}  {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top_y = max(y1 - th - 10, 0)
        cv2.rectangle(frame, (x1, top_y), (x1 + tw + 10, top_y + th + 8), color, -1)
        cv2.putText(
            frame,
            tag,
            (x1 + 5, top_y + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (18, 18, 22),
            2
        )

    pts = pose_info.get("landmarks_px", [])
    if pts:
        for px, py in pts:
            cv2.circle(frame, (px, py), 3, (0, 220, 255), -1)


def fit_feed_to_box(frame, box_w, box_h):
    fh, fw = frame.shape[:2]
    scale = min(box_w / max(fw, 1), box_h / max(fh, 1))
    nw = max(int(fw * scale), 1)
    nh = max(int(fh * scale), 1)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((box_h, box_w, 3), (16, 17, 22), dtype=np.uint8)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def build_dashboard_ui(
    raw_frame,
    boxes_to_draw,
    pose_info,
    detected_in_frame,
    counts,
    active_alerts,
    alert_triggered,
    max_streak,
    fps,
    frame_count,
    total_alerts,
    alarm_enabled,
    is_recording,
    recent_events
):
    draw_overlays_on_frame(raw_frame, boxes_to_draw, pose_info, alert_triggered)

    ui = np.full((CANVAS_H, CANVAS_W, 3), (12, 14, 19), dtype=np.uint8)

    # Top Header Bar
    header_h = 56
    cv2.rectangle(ui, (0, 0), (CANVAS_W, header_h), (20, 23, 31), -1)
    cv2.line(ui, (0, header_h), (CANVAS_W, header_h), (45, 50, 66), 1)

    cv2.putText(
        ui,
        "DRIVER ATTENTION & DROWSINESS MONITOR",
        (24, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        (242, 245, 252),
        2
    )

    if is_recording:
        cv2.circle(ui, (CANVAS_W - 485, 30), 6, (60, 60, 245), -1)
        cv2.putText(ui, "REC", (CANVAS_W - 472, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (95, 95, 250), 2)

    alarm_tag = "ALARM: ON" if alarm_enabled else "ALARM: MUTED"
    alarm_col = (90, 215, 115) if alarm_enabled else (135, 142, 158)
    cv2.putText(
        ui,
        f"FPS: {fps:.1f}   |   {alarm_tag}   |   [Q] Quit & Save  [M] Mute",
        (CANVAS_W - 430, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        alarm_col,
        1
    )

    # Left Camera Viewport
    pad = 14
    feed_area_w = CANVAS_W - PANEL_W - pad * 3
    feed_area_h = CANVAS_H - header_h - pad * 2

    cv2.rectangle(
        ui,
        (pad, header_h + pad),
        (pad + feed_area_w, header_h + pad + feed_area_h),
        (22, 25, 34),
        -1
    )
    border_col = (60, 60, 245) if alert_triggered else (52, 58, 76)
    cv2.rectangle(
        ui,
        (pad, header_h + pad),
        (pad + feed_area_w, header_h + pad + feed_area_h),
        border_col,
        2
    )

    fitted_feed = fit_feed_to_box(raw_frame, feed_area_w - 8, feed_area_h - 8)
    fx0 = pad + 4
    fy0 = header_h + pad + 4
    ui[fy0:fy0 + fitted_feed.shape[0], fx0:fx0 + fitted_feed.shape[1]] = fitted_feed

    if alert_triggered:
        banner_txt = f"WARNING: {' | '.join(active_alerts)}"
        cv2.rectangle(ui, (fx0 + 12, fy0 + 12), (fx0 + fitted_feed.shape[1] - 12, fy0 + 54), (40, 25, 195), -1)
        cv2.putText(ui, banner_txt, (fx0 + 24, fy0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

    # Right Sidebar Panel
    px = pad * 2 + feed_area_w
    py = header_h + pad
    pw = PANEL_W
    ph = feed_area_h

    cv2.rectangle(ui, (px, py), (px + pw, py + ph), (20, 23, 31), -1)
    cv2.rectangle(ui, (px, py), (px + pw, py + ph), (45, 50, 66), 1)

    if alert_triggered:
        st_title = "ALERT TRIGGERED"
        st_sub = " | ".join(active_alerts)
        st_bg = (48, 22, 28)
        st_fg = (75, 75, 250)
    elif "awake" in detected_in_frame and not (detected_in_frame & RISK_CLASSES):
        st_title = "DRIVER ATTENTIVE"
        st_sub = "Normal posture & focus"
        st_bg = (22, 46, 32)
        st_fg = (95, 215, 115)
    elif detected_in_frame:
        st_title = "RISK / MONITORING"
        st_sub = ", ".join(sorted(detected_in_frame))
        st_bg = (46, 35, 20)
        st_fg = (50, 175, 255)
    else:
        st_title = "NO FACE DETECTED"
        st_sub = "Align face or check angle"
        st_bg = (30, 33, 42)
        st_fg = (155, 162, 178)

    cv2.rectangle(ui, (px + 14, py + 12), (px + pw - 14, py + 88), st_bg, -1)
    cv2.rectangle(ui, (px + 14, py + 12), (px + pw - 14, py + 88), st_fg, 2)
    cv2.putText(ui, st_title, (px + 24, py + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.68, st_fg, 2)
    cv2.putText(ui, st_sub[:42], (px + 24, py + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (224, 228, 238), 1)

    pose_state = pose_info.get("pose_state", "NO FACE")
    pitch = pose_info.get("pitch_deg")
    yaw = pose_info.get("yaw_deg")
    drop_r = pose_info.get("drop_ratio")
    pose_line = f"Pose: {pose_state}"
    if pitch is not None and yaw is not None:
        pose_line += f" | P:{pitch:+.0f} Y:{yaw:+.0f}"
    if drop_r is not None:
        pose_line += f" R:{drop_r:.2f}"
    cv2.putText(ui, pose_line[:48], (px + 16, py + 107), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 190, 210), 1)

    bar_y = py + 120
    cv2.putText(ui, "RISK STREAK METER", (px + 16, bar_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 174, 192), 1)
    bar_top = bar_y + 8
    bar_w = pw - 32
    bar_h = 18
    cv2.rectangle(ui, (px + 16, bar_top), (px + 16 + bar_w, bar_top + bar_h), (34, 38, 50), -1)

    ratio = min(max_streak / max(ALERT_CONSEC_FRAMES, 1), 1.0)
    fill_w = int(bar_w * ratio)
    fill_col = (60, 60, 245) if ratio >= 1.0 else (45, 165, 255)
    if fill_w > 0:
        cv2.rectangle(ui, (px + 16, bar_top), (px + 16 + fill_w, bar_top + bar_h), fill_col, -1)

    cv2.putText(
        ui,
        f"{max_streak} / {ALERT_CONSEC_FRAMES} frames",
        (px + 22, bar_top + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (245, 247, 252),
        1
    )

    sec_y = bar_top + bar_h + 22
    cv2.putText(ui, "DRIVER STATES (FUSED)", (px + 16, sec_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 174, 192), 1)

    row_y = sec_y + 19
    for cls_name in ALL_CLASSES:
        active = cls_name in detected_in_frame
        c_val = counts.get(cls_name, 0)

        cv2.rectangle(
            ui,
            (px + 16, row_y - 13),
            (px + pw - 16, row_y + 9),
            (32, 36, 48) if active else (25, 28, 38),
            -1
        )

        dot_col = (90, 215, 115) if (active and cls_name == "awake") else (
            (60, 60, 245) if (active and cls_name in RISK_CLASSES) else (75, 82, 98)
        )
        cv2.circle(ui, (px + 27, row_y - 2), 4, dot_col, -1)

        label_col = (242, 245, 252) if active else (132, 138, 154)
        cv2.putText(ui, cls_name, (px + 40, row_y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.49, label_col, 1)

        state_txt = f"ACTIVE ({max(c_val, 1)})" if active else "-"
        cv2.putText(ui, state_txt, (px + pw - 115, row_y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, label_col, 1)

        row_y += 29

    log_y = row_y + 4
    cv2.putText(ui, "RECENT ALERTS", (px + 16, log_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (165, 174, 192), 1)
    ev_y = log_y + 18
    for ev_txt in list(recent_events)[-2:]:
        cv2.putText(ui, ev_txt[:46], (px + 18, ev_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 125, 125), 1)
        ev_y += 17
    if not recent_events:
        cv2.putText(ui, "No alerts triggered yet", (px + 18, ev_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 128, 145), 1)

    foot_y = py + ph - 44
    cv2.line(ui, (px + 16, foot_y - 8), (px + pw - 16, foot_y - 8), (45, 50, 66), 1)
    cv2.putText(
        ui,
        f"Frames: {frame_count}   |   Alert Frames: {total_alerts}",
        (px + 18, foot_y + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (188, 196, 212),
        1
    )
    cv2.putText(
        ui,
        f"MP Pose: {'ON' if HAS_MEDIAPIPE else 'OFF'}   |   Smoking Conf: {CLASS_CONF['smoking']:.2f}",
        (px + 18, foot_y + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (140, 148, 165),
        1
    )

    return ui


def main():
    model = YOLO(MODEL_PATH)
    class_names = model.names
    face_mesh = init_face_mesh()

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{SOURCE}'.")
        if face_mesh is not None:
            face_mesh.close()
        return

    writer = None
    target_size = None
    temp_record_path = None
    final_output_path = None
    recorded_frames = 0

    if SAVE_OUTPUT:
        final_output_path = resolve_output_path(OUTPUT_PATH, AUTO_TIMESTAMP_OUTPUT)
        root, ext = os.path.splitext(final_output_path)
        temp_record_path = f"{root}_raw_tmp{ext or '.mp4'}"
        cap_fps = cap.get(cv2.CAP_PROP_FPS)
        init_fps = cap_fps if (cap_fps and cap_fps > 5.0) else 20.0
        writer, target_size, temp_record_path = create_video_writer(
            temp_record_path, CANVAS_W, CANVAS_H, init_fps
        )
        if writer is None:
            print("Warning: Could not initialize VideoWriter. Continuing without saving video.")
        else:
            print(f"Recording session... Output will save to: {os.path.abspath(final_output_path)}")

    history = deque(maxlen=HISTORY_WINDOW)
    recent_events = deque(maxlen=4)
    risk_streaks = {cls_name: 0 for cls_name in RISK_CLASSES}
    no_face_streak = 0
    alarm_enabled = ENABLE_ALARM
    last_alarm_time = 0.0
    last_logged_alert = ""
    alarm_timestamps = []
    total_alerts = 0
    frame_count = 0

    start_time = time.time()
    prev_time = start_time

    print("Starting Driver Attention Monitor... Press 'q' to quit & save, 'm' to mute/unmute alarm.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if SOURCE == 0:
                frame = cv2.flip(frame, 1)

            results = model.predict(
                source=frame,
                imgsz=IMG_SIZE,
                conf=DEFAULT_CONF,
                iou=IOU_THRESHOLD,
                agnostic_nms=AGNOSTIC_NMS,
                verbose=False
            )

            pose_info = estimate_head_pose_and_landmarks(frame, face_mesh)
            boxes_to_draw, raw_present, counts = parse_detections(results, class_names)
            fused_present = fuse_pose_with_detections(raw_present, pose_info)
            smoothed_present = smooth_detections(fused_present, history)

            active_alerts, alert_triggered, max_streak, no_face_streak = evaluate_alerts_and_streaks(
                smoothed_present=smoothed_present,
                boxes_to_draw=boxes_to_draw,
                pose_info=pose_info,
                risk_streaks=risk_streaks,
                no_face_streak=no_face_streak,
                alert_consec_frames=ALERT_CONSEC_FRAMES
            )

            now = time.time()
            elapsed_since_start = max(now - start_time, 0.0)

            if alert_triggered:
                total_alerts += 1
                summary = ", ".join(active_alerts[:2])
                if summary != last_logged_alert or (now - last_alarm_time) >= ALARM_COOLDOWN_SEC:
                    ts_str = datetime.now().strftime("%H:%M:%S")
                    recent_events.append(f"[{ts_str}] {summary}")
                    last_logged_alert = summary

                if alarm_enabled and (now - last_alarm_time) >= ALARM_COOLDOWN_SEC:
                    last_alarm_time = now
                    alarm_timestamps.append(elapsed_since_start)
                    play_alarm_async()

            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            dashboard = build_dashboard_ui(
                raw_frame=frame,
                boxes_to_draw=boxes_to_draw,
                pose_info=pose_info,
                detected_in_frame=smoothed_present,
                counts=counts,
                active_alerts=active_alerts,
                alert_triggered=alert_triggered,
                max_streak=max_streak,
                fps=fps,
                frame_count=frame_count,
                total_alerts=total_alerts,
                alarm_enabled=alarm_enabled,
                is_recording=(writer is not None),
                recent_events=recent_events
            )

            if writer is not None:
                if (dashboard.shape[1], dashboard.shape[0]) != target_size:
                    out_frame = cv2.resize(dashboard, target_size)
                else:
                    out_frame = dashboard
                writer.write(out_frame)
                recorded_frames += 1

            if SHOW_PREVIEW:
                cv2.imshow(WINDOW_NAME, dashboard)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("m"):
                    alarm_enabled = not alarm_enabled
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

    finally:
        total_elapsed = max(time.time() - start_time, 1e-3)
        cap.release()
        if writer is not None:
            writer.release()
        if face_mesh is not None:
            face_mesh.close()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()

    saved_path = None
    if SAVE_OUTPUT and temp_record_path and os.path.exists(temp_record_path) and recorded_frames > 0:
        actual_avg_fps = recorded_frames / total_elapsed
        synced_video = remux_video_to_actual_fps(temp_record_path, final_output_path, actual_avg_fps)
        saved_path = synced_video

        if BAKE_AUDIO_INTO_VIDEO and alarm_timestamps:
            root, _ = os.path.splitext(synced_video)
            wav_path = f"{root}_alarm.wav"
            render_alarm_wav(wav_path, total_elapsed, alarm_timestamps)
            merged_path, ok_mux = mux_video_and_audio(synced_video, wav_path, final_output_path)
            if ok_mux:
                saved_path = merged_path
                try:
                    if os.path.exists(wav_path):
                        os.remove(wav_path)
                except OSError:
                    pass
                print("Merged beep sound track into recorded video.")
            else:
                print(f"ffmpeg not found; separate alarm track saved at: {os.path.abspath(wav_path)}")

    print(f"Finished. Processed {frame_count} frames | Total alert frames: {total_alerts}")
    if saved_path:
        print(f"Saved recorded video ({recorded_frames} frames) -> {os.path.abspath(saved_path)}")


if __name__ == "__main__":
    main()