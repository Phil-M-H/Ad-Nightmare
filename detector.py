import sys
import urllib.request
from pathlib import Path
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = Path("face_landmarker.task")

def download_model():
    if MODEL_PATH.exists():
        return
    print("downloading face_landmarker.task", flush=True)
    urllib.request.urlretrieve(("https://storage.googleapis.com/mediapipe-models/"
                                "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
                               , MODEL_PATH)
    print("model downloaded")

# ── Landmark indices ───────────────────────────────────────────────────────────
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER  = 473

RIGHT_EYE_INNER  = 362;  RIGHT_EYE_OUTER  = 263
LEFT_EYE_INNER   = 133;  LEFT_EYE_OUTER   = 33
RIGHT_EYE_TOP    = 386;  RIGHT_EYE_BOTTOM = 374
LEFT_EYE_TOP     = 159;  LEFT_EYE_BOTTOM  = 145

POSE_IDS = [1, 152, 33, 263, 61, 291]
POSE_3D  = np.array([
    [  0.0,    0.0,    0.0],
    [  0.0, -330.0,  -65.0],
    [-225.0,  170.0, -135.0],
    [ 225.0,  170.0, -135.0],
    [-150.0, -150.0, -125.0],
    [ 150.0, -150.0, -125.0],
], dtype=np.float64)

# ── Geometry helpers ──────────────────────────────────────────────────────────
def pt(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h], dtype=np.float64)

def iris_offset(lm, iris_id, inner_id, outer_id, top_id, bot_id, w, h):
    # normalized (horiz, vert) iris position within eye socket
    iris  = pt(lm, iris_id,  w, h)
    inner = pt(lm, inner_id, w, h)
    outer = pt(lm, outer_id, w, h)
    top   = pt(lm, top_id,   w, h)
    bot   = pt(lm, bot_id,   w, h)
    cx = (inner + outer) / 2
    cy = (top   + bot  ) / 2
    hw = np.linalg.norm(outer - inner) / 2 + 1e-6
    hh = np.linalg.norm(bot   - top  ) / 2 + 1e-6
    return (iris[0] - cx[0]) / hw, (iris[1] - cy[1]) / hh

def head_pose(lm, w, h):
    pts2d = np.array([[lm[i].x*w, lm[i].y*h] for i in POSE_IDS], dtype=np.float64)
    cam   = np.array([[w, 0, w/2],[0, w, h/2],[0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(POSE_3D, pts2d, cam, np.zeros((4,1)),
                               flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return float(angles[0]), float(angles[1])

EYE_WEIGHT = 1.8   # how heavily iris position feeds into gaze estimate

GAZE_H_THRESH = 13.0
GAZE_V_THRESH = 13.0

def combined_gaze(pitch, yaw, ih, iv, baseline):
    bp, by, bih, biv = baseline

    d_yaw = yaw   - by
    d_pitch = pitch - bp
    d_ih = ih - bih
    d_iv = iv - biv
    gaze_h = d_yaw - EYE_WEIGHT * d_ih * 15
    gaze_v = d_pitch - EYE_WEIGHT * d_iv * 15

    return gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv

def classify(gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv):
    reasons = []
    if abs(gaze_h) > GAZE_H_THRESH:
        reasons.append(f"gaze {'right' if gaze_h>0 else 'left'} ({gaze_h:+.0f})")
    if abs(gaze_v) > GAZE_V_THRESH:
        reasons.append(f"gaze {'down' if gaze_v>0 else 'up'} ({gaze_v:+.0f})")
    on = len(reasons) == 0
    return on, ("Looking at screen" if on else "Distracted - " + ", ".join(reasons))


# calibration improvement ideas:
# "start calibration" button, with paragraph explaining what do to during calibration, except the real calibration
# happens during the fractions of seconds before the user clicks any button
CALIB_FRAMES = 45

class Calibrator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.samples = deque(maxlen=CALIB_FRAMES)
        self.baseline = None
        self.done = False

    def feed(self, pitch, yaw, ih, iv):
        self.samples.append((pitch, yaw, ih, iv))
        if len(self.samples) == CALIB_FRAMES:
            self.baseline = np.array(self.samples).mean(axis=0)
            self.done = True

    @property
    def progress(self):
        return len(self.samples) / CALIB_FRAMES

# ---------------------------------------Drawing ---------------------------------------------
GREEN = (50, 200, 80)
RED   = (40, 70, 220)
WHITE = (255, 255, 255)
GREY  = (150, 150, 150)

def draw_gaze_meter(frame, gaze_h, gaze_v, cx, cy, radius=40):
    #crosshair
    cv2.circle(frame, (cx, cy), radius, (60, 60, 60), -1)
    cv2.circle(frame, (cx, cy), radius, GREY, 1)
    #threshold circle
    tr = int(radius * GAZE_H_THRESH / 25)
    cv2.circle(frame, (cx, cy), tr, (80, 80, 150), 1)
    # gaze dot
    dx = int(np.clip(gaze_h / 25 * radius, -radius, radius))
    dy = int(np.clip(gaze_v / 25 * radius, -radius, radius))
    dot_col = GREEN if (abs(gaze_h) < GAZE_H_THRESH and abs(gaze_v) < GAZE_V_THRESH) else RED
    cv2.circle(frame, (cx + dx, cy + dy), 5, dot_col, -1)
    cv2.line(frame, (cx - radius + 4, cy), (cx + radius - 4, cy), GREY, 1)
    cv2.line(frame, (cx, cy - radius + 4), (cx, cy + radius - 4), GREY, 1)

def draw_ui(frame, state, calib, gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv):
    fh, fw = frame.shape[:2]

    if not calib.done:
        pct = int(calib.progress * fw)
        cv2.rectangle(frame, (0, 0), (fw, 52), (30, 30, 30), -1)
        cv2.rectangle(frame, (0, 0), (pct, 52), (160, 120, 20), -1)
        cv2.putText(frame, f"Calibrating - look straight ahead  {int(calib.progress*100)}%",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 2, cv2.LINE_AA)
        return

    on, reason = state
    color = GREEN if on else RED
    cv2.rectangle(frame, (0, 0), (fw, 52), color, -1)
    cv2.putText(frame, reason, (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 2, cv2.LINE_AA)

    # Gaze meter (bot right)
    meter_r = 38
    draw_gaze_meter(frame, gaze_h, gaze_v,
                    cx=fw - meter_r - 10, cy=fh - meter_r - 10, radius=meter_r)
    cv2.putText(frame, "gaze", (fw - meter_r*2 - 2, fh - meter_r*2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, GREY, 1)

    # Debug text (bot left)
    lines = [
        f"head  yaw {d_yaw:+.1f}°   pitch {d_pitch:+.1f}°",
        f"iris  H {d_ih:+.3f}   V {d_iv:+.3f}",
        f"gaze  H {gaze_h:+.1f}   V {gaze_v:+.1f}",
        "R=recalibrate   Q=quit",
    ]
    for i, txt in enumerate(lines):
        cv2.putText(frame, txt, (10, fh - 14 - i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1, cv2.LINE_AA)

    # Status dot
    cv2.circle(frame, (fw - 28, 26), 11, color, -1)
    cv2.circle(frame, (fw - 28, 26), 11, WHITE, 2)

def main():
    download_model()

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Could not open webcam.")

    print("Gaze Detector - look straight at camera to calibrate. R=recalibrate  Q=quit")
    calib = Calibrator()
    state = (True, "Calibrating…")
    gaze_h = gaze_v = d_yaw = d_pitch = d_ih = d_iv = 0.0

    with mp_vision.FaceLandmarker.create_from_options(opts) as det:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            result = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

            if result.face_landmarks:
                lm = result.face_landmarks[0]

                rih, riv = iris_offset(lm, RIGHT_IRIS_CENTER,
                                       RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
                                       RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, w, h)
                lih, liv = iris_offset(lm, LEFT_IRIS_CENTER,
                                       LEFT_EYE_INNER, LEFT_EYE_OUTER,
                                       LEFT_EYE_TOP, LEFT_EYE_BOTTOM, w, h)
                ih = (rih + lih) / 2
                iv = (riv + liv) / 2

                pitch, yaw = head_pose(lm, w, h)

                if not calib.done:
                    calib.feed(pitch, yaw, ih, iv)
                else:
                    gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv = \
                        combined_gaze(pitch, yaw, ih, iv, calib.baseline)
                    state = classify(gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv)
                    status = "on" if state[0] else "off"
                    print(f"\r{status}  gaze_h={gaze_h:+.1f}  gaze_v={gaze_v:+.1f}  "
                          f"(head yaw={d_yaw:+.1f}° iris_h={d_ih:+.3f})")

                # Iris dots
                dot_col = GREEN if (calib.done and state[0]) else (RED if calib.done else WHITE)
                for idx in [RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER]:
                    x, y = int(lm[idx].x * w), int(lm[idx].y * h)
                    cv2.circle(frame, (x, y), 3, dot_col, -1)

                draw_ui(frame, state, calib,
                        gaze_h, gaze_v, d_yaw, d_pitch, d_ih, d_iv)
            else:
                cv2.putText(frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2)
                print("No face detected")

            cv2.imshow("Gaze Detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                calib.reset()
                state = (True, "Calibrating…")
                gaze_h = gaze_v = d_yaw = d_pitch = d_ih = d_iv = 0.0

    cap.release()
    cv2.destroyAllWindows()
    print()

if __name__ == "__main__":
    main()