"""
Gaze Detector — works with MediaPipe 0.10+ (new Tasks API)
============================================================
Install:
    pip install mediapipe opencv-python numpy

The script auto-downloads the required .task model file (~30 MB) on first run.
Press Q in the window to quit.
"""

import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Model download ─────────────────────────────────────────────────────────────
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path("face_landmarker.task")

def download_model():
    if MODEL_PATH.exists():
        return
    print("Downloading face_landmarker.task model (~30 MB) …", flush=True)
    def _progress(count, block, total):
        pct = min(count * block / total * 100, 100)
        print(f"\r  {pct:.0f}%", end="", flush=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=_progress)
    print("\r  Done.      ")

# ── Landmark indices ──────────────────────────────────────────────────────────
LEFT_IRIS   = [474, 475, 476, 477]
RIGHT_IRIS  = [469, 470, 471, 472]

LEFT_EYE_INNER  = 133
LEFT_EYE_OUTER  = 33
RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263

POSE_LM_IDS = [1, 152, 33, 263, 61, 291]
POSE_3D_REF = np.array([
    [  0.0,    0.0,    0.0],
    [  0.0, -330.0,  -65.0],
    [-225.0,  170.0, -135.0],
    [ 225.0,  170.0, -135.0],
    [-150.0, -150.0, -125.0],
    [ 150.0, -150.0, -125.0],
], dtype=np.float64)

# ── Helpers ───────────────────────────────────────────────────────────────────
def lm_xy(lm_list, idx, w, h):
    lm = lm_list[idx]
    return np.array([lm.x * w, lm.y * h])

def iris_h_offset(lm_list, iris_ids, inner_id, outer_id, w, h):
    iris_center = np.mean([lm_xy(lm_list, i, w, h) for i in iris_ids], axis=0)
    inner = lm_xy(lm_list, inner_id, w, h)
    outer = lm_xy(lm_list, outer_id, w, h)
    span  = np.linalg.norm(outer - inner)
    if span < 1e-6:
        return 0.0
    axis = (outer - inner) / span
    pos  = np.dot(iris_center - inner, axis) / span
    return (pos - 0.5) * 2.0

def head_pose(lm_list, w, h):
    img_pts = np.array(
        [[lm_list[i].x * w, lm_list[i].y * h] for i in POSE_LM_IDS],
        dtype=np.float64)
    focal   = float(w)
    cam_mat = np.array([[focal, 0, w / 2],
                        [0, focal, h / 2],
                        [0,     0,     1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(POSE_3D_REF, img_pts, cam_mat,
                               np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return angles[0], angles[1]

def classify(pitch, yaw, iris_h, iris_v,
             yaw_t=15, pitch_t=15, ih_t=0.35, iv_t=0.25):
    reasons = []
    if abs(yaw)    > yaw_t:   reasons.append(f"head {'right' if yaw > 0 else 'left'} {yaw:.0f}°")
    if abs(pitch)  > pitch_t: reasons.append(f"head {'up' if pitch > 0 else 'down'} {pitch:.0f}°")
    if abs(iris_h) > ih_t:    reasons.append(f"eyes {'right' if iris_h > 0 else 'left'} {iris_h:.2f}")
    if abs(iris_v) > iv_t:    reasons.append(f"eyes {'down' if iris_v > 0 else 'up'} {iris_v:.2f}")
    on = len(reasons) == 0
    return on, ("Looking at screen" if on else "Distracted – " + ", ".join(reasons))

def draw_overlay(frame, on, reason, pitch, yaw, ih, iv):
    h, w = frame.shape[:2]
    color = (50, 200, 80) if on else (40, 70, 210)
    cv2.rectangle(frame, (0, 0), (w, 52), color, -1)
    cv2.putText(frame, reason, (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    for i, txt in enumerate([f"Yaw {yaw:+.1f}°", f"Pitch {pitch:+.1f}°",
                             f"Iris H {ih:+.2f}", f"Iris V {iv:+.2f}"]):
        cv2.putText(frame, txt, (10, h - 18 - i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.circle(frame, (w - 28, 26), 11, color, -1)
    cv2.circle(frame, (w - 28, 26), 11, (255, 255, 255), 2)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    download_model()

    base_opts = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
    opts = mp_vision.FaceLandmarkerOptions(
        base_options=base_opts,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("❌  Could not open webcam.")

    print("Gaze Detector running — press Q to quit.")

    with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(mp_img)

            if result.face_landmarks:
                lm = result.face_landmarks[0]

                ih_l   = iris_h_offset(lm, LEFT_IRIS,  LEFT_EYE_INNER,  LEFT_EYE_OUTER,  w, h)
                ih_r   = iris_h_offset(lm, RIGHT_IRIS, RIGHT_EYE_INNER, RIGHT_EYE_OUTER, w, h)
                iris_h = (ih_l + ih_r) / 2.0

                nose_y = lm[6].y
                iris_y = np.mean([lm[i].y for i in LEFT_IRIS + RIGHT_IRIS])
                iris_v = (iris_y - nose_y) * 6

                pitch, yaw = head_pose(lm, w, h)
                on, reason = classify(pitch, yaw, iris_h, iris_v)
                draw_overlay(frame, on, reason, pitch, yaw, iris_h, iris_v)

                status = "✅ ON SCREEN" if on else "❌ DISTRACTED"
                print(f"\r{status}  yaw={yaw:+.1f}°  pitch={pitch:+.1f}°  "
                      f"iris_h={iris_h:+.2f}  iris_v={iris_v:+.2f}    ", end="")
            else:
                cv2.putText(frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 200), 2)
                print("\rNo face detected                              ", end="")

            cv2.imshow("Gaze Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print()

if __name__ == "__main__":
    main()