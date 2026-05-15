"""
data_collection.py
------------------
Captures hand images from webcam and saves them into class folders.
Usage:
    python data_collection.py
Controls:
    - Press the NUMBER KEY shown on screen to select the class to collect.
    - Press SPACEBAR to start/pause auto-capture.
    - Press Q to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ─── Configuration ────────────────────────────────────────────────────────────
CLASSES = ["hello", "yes", "no", "thankyou", "please"]
DATASET_DIR = "dataset"
IMG_SIZE = 64           # pixels – square crop saved to disk
TARGET_IMAGES = 300     # target images per class
CAPTURE_INTERVAL = 0.08 # seconds between auto-captures (~12 fps)
PADDING = 30            # extra pixels around hand bounding box

# ─── MediaPipe Setup ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ─── Create directories ───────────────────────────────────────────────────────
for cls in CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)


def count_images(cls: str) -> int:
    folder = os.path.join(DATASET_DIR, cls)
    return len([f for f in os.listdir(folder) if f.endswith(".jpg")])


def get_hand_crop(frame, hand_landmarks, h, w):
    """Return a square-padded crop of the hand region, or None on failure."""
    x_coords = [lm.x * w for lm in hand_landmarks.landmark]
    y_coords = [lm.y * h for lm in hand_landmarks.landmark]

    x_min = max(0, int(min(x_coords)) - PADDING)
    y_min = max(0, int(min(y_coords)) - PADDING)
    x_max = min(w, int(max(x_coords)) + PADDING)
    y_max = min(h, int(max(y_coords)) + PADDING)

    if x_max <= x_min or y_max <= y_min:
        return None, None

    crop = frame[y_min:y_max, x_min:x_max]

    # Make square by padding shorter side
    ch, cw = crop.shape[:2]
    if ch != cw:
        side = max(ch, cw)
        square = np.ones((side, side, 3), dtype="uint8") * 128
        y_off = (side - ch) // 2
        x_off = (side - cw) // 2
        square[y_off:y_off+ch, x_off:x_off+cw] = crop
        crop = square

    crop_resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    bbox = (x_min, y_min, x_max, y_max)
    return crop_resized, bbox


def draw_hud(frame, selected_class, capturing, counts):
    """Overlay instructions and counts onto the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 130), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status = "[ CAPTURING ]" if capturing else "[ PAUSED ]"
    colour = (0, 220, 80) if capturing else (0, 80, 220)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)

    if selected_class is not None:
        cv2.putText(frame, f"Class: {CLASSES[selected_class].upper()}  ({counts[selected_class]}/{TARGET_IMAGES})",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 100), 2)

    hint = "  |  ".join([f"{i+1}:{c}" for i, c in enumerate(CLASSES)])
    cv2.putText(frame, hint, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    cv2.putText(frame, "SPACE=start/stop   Q=quit", (10, 125),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    selected_class = 0
    capturing = False
    last_capture_time = 0
    counts = {i: count_images(CLASSES[i]) for i in range(len(CLASSES))}

    print("\n=== Sign Language Data Collector ===")
    print("Keys: 1-5 select class | SPACE start/stop | Q quit\n")
    for i, cls in enumerate(CLASSES):
        print(f"  {i+1} → {cls:10s}  [{counts[i]}/{TARGET_IMAGES} images]")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame grab failed.")
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        crop_img, bbox = None, None
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            crop_img, bbox = get_hand_crop(frame, lm, h, w)
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 100), 2)

        draw_hud(frame, selected_class, capturing, counts)

        # Auto capture
        now = time.time()
        if (capturing
                and crop_img is not None
                and now - last_capture_time >= CAPTURE_INTERVAL
                and counts[selected_class] < TARGET_IMAGES):
            cls_name = CLASSES[selected_class]
            img_path = os.path.join(DATASET_DIR, cls_name,
                                    f"{cls_name}_{counts[selected_class]:04d}.jpg")
            cv2.imwrite(img_path, crop_img)
            counts[selected_class] += 1
            last_capture_time = now

            if counts[selected_class] >= TARGET_IMAGES:
                capturing = False
                print(f"[✓] {cls_name}: {TARGET_IMAGES} images collected.")

        # Preview thumbnail
        if crop_img is not None:
            thumb = cv2.resize(crop_img, (96, 96))
            frame[h-106:h-10, w-106:w-10] = thumb
            cv2.rectangle(frame, (w-108, h-108), (w-8, h-8), (0, 255, 100), 2)

        cv2.imshow("Data Collection - Sign Language", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            capturing = not capturing
            if capturing:
                print(f"[●] Capturing: {CLASSES[selected_class]}")
            else:
                print("[■] Paused")
        elif ord("1") <= key <= ord("5"):
            selected_class = key - ord("1")
            capturing = False
            print(f"[→] Selected: {CLASSES[selected_class]}  ({counts[selected_class]} images)")

    cap.release()
    cv2.destroyAllWindows()
    print("\nFinal counts:")
    for i, cls in enumerate(CLASSES):
        print(f"  {cls:10s}: {counts[i]} images")


if __name__ == "__main__":
    main()
