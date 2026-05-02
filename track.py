import os
import time
import cv2
import numpy as np
import mediapipe as mp
import winsound


# ---------- utils ----------
def abs_path_from_script(*parts):
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, *parts)


def find_existing_path(candidates):
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


# ---------- overlay ----------
def load_overlay_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3].astype(np.float32) / 255.0
        return bgr, alpha
    else:
        return img, None


def overlay_fullscreen(frame, overlay_bgr, overlay_alpha=None):
    h, w = frame.shape[:2]
    overlay = cv2.resize(overlay_bgr, (w, h), interpolation=cv2.INTER_AREA)

    if overlay_alpha is None:
        return overlay.copy()

    alpha = cv2.resize(overlay_alpha, (w, h), interpolation=cv2.INTER_AREA)
    alpha_3 = np.dstack([alpha] * 3)

    blended = (
        overlay.astype(np.float32) * alpha_3 +
        frame.astype(np.float32) * (1.0 - alpha_3)
    ).astype(np.uint8)

    return blended


# ---------- sound ----------
def play_alert_sound(sound_path):
    winsound.PlaySound(
        sound_path,
        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP
    )


def stop_alert_sound():
    winsound.PlaySound(None, winsound.SND_PURGE)


# ---------- head pose ----------
def estimate_yaw(face_landmarks, w, h, cam_matrix):
    NOSE = 1
    CHIN = 152
    LE = 33
    RE = 263
    LM = 61
    RM = 291

    idx = [NOSE, CHIN, LE, RE, LM, RM]
    img_pts = np.array(
        [[face_landmarks[i].x * w, face_landmarks[i].y * h] for i in idx],
        dtype=np.float32
    )

    model_pts = np.array([
        [0, 0, 0],
        [0, -63.6, -12.5],
        [-43.3, 32.7, -26.0],
        [43.3, 32.7, -26.0],
        [-28.9, -28.9, -24.1],
        [28.9, -28.9, -24.1],
    ], dtype=np.float32)

    ok, rvec, _ = cv2.solvePnP(
        model_pts, img_pts, cam_matrix,
        np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not ok:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    yaw = np.arctan2(-rmat[2, 0], sy)
    return float(np.degrees(yaw))


# ---------- main ----------
def main():
    model_path = find_existing_path([
        abs_path_from_script("face_landmarker.task"),
        abs_path_from_script("models", "face_landmarker.task"),
    ])
    image_path = find_existing_path([
        abs_path_from_script("alert.png"),
        abs_path_from_script("alert.jpg"),
    ])
    sound_path = find_existing_path([
        abs_path_from_script("alert.wav"),
    ])

    if not model_path or not image_path or not sound_path:
        print("❌ Не хватает файлов:")
        print("  face_landmarker.task")
        print("  alert.png / alert.jpg")
        print("  alert.wav")
        return

    overlay_bgr, overlay_alpha = load_overlay_image(image_path)

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera error")

    t0 = time.time()
    YAW_THRESHOLD = 22.0
    was_overlay = False

    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            cam_matrix = np.array([
                [w, 0, w / 2],
                [0, w, h / 2],
                [0, 0, 1]
            ], dtype=np.float32)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((time.time() - t0) * 1000)

            result = landmarker.detect_for_video(mp_image, ts)

            show_overlay = True
            yaw = None

            if result.face_landmarks:
                yaw = estimate_yaw(result.face_landmarks[0], w, h, cam_matrix)
                if yaw is not None and abs(yaw) < YAW_THRESHOLD:
                    show_overlay = False

            # звук
            if show_overlay and not was_overlay:
                play_alert_sound(sound_path)
            elif not show_overlay and was_overlay:
                stop_alert_sound()
            was_overlay = show_overlay

            # изображение
            if show_overlay:
                frame = overlay_fullscreen(frame, overlay_bgr, overlay_alpha)

            cv2.imshow("Look-Away Alert", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

    stop_alert_sound()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
