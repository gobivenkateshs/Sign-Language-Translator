"""
predict_realtime.py
-------------------
Real-time sign language prediction using the trained CNN model.
Usage:
    python predict_realtime.py

Controls:
    Q  – quit
    R  – reset prediction history
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import collections
import time
from collections import Counter

import tensorflow as tf

# ─── Configuration ────────────────────────────────────────────────────────────
MODEL_PATH   = os.path.join("model", "sign_model.h5")
CLASSES_PATH = os.path.join("model", "class_names.txt")

IMG_SIZE          = 64
CONFIDENCE_THRESH = 0.70   # raw model softmax threshold to enter vote history
MIN_VOTE_RATIO    = 0.40   # fraction of history window that must agree to show label
SMOOTH_WINDOW     = 15     # frames for majority-vote smoothing
PADDING           = 30

# Display colours (BGR)
COL_GREEN  = (0,  220,  80)
COL_BLUE   = (255, 140,  0)
COL_WHITE  = (255, 255, 255)
COL_GREY   = (150, 150, 150)
COL_RED    = (60,  60,  220)

# ─── Load model & classes ─────────────────────────────────────────────────────

def load_resources():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Train the model first.")
    if not os.path.exists(CLASSES_PATH):
        raise FileNotFoundError(
            f"class_names.txt not found at '{CLASSES_PATH}'.")

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH) as f:
        classes = [line.strip() for line in f if line.strip()]
    print(f"[✓] Model loaded — classes: {classes}")
    return model, classes

# ─── MediaPipe ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands    = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_hand_crop(frame, lm, h, w):
    """Crop & square-pad the hand region; return (crop_rgb, bbox) or (None, None)."""
    x_coords = [p.x * w for p in lm.landmark]
    y_coords = [p.y * h for p in lm.landmark]

    x_min = max(0, int(min(x_coords)) - PADDING)
    y_min = max(0, int(min(y_coords)) - PADDING)
    x_max = min(w, int(max(x_coords)) + PADDING)
    y_max = min(h, int(max(y_coords)) + PADDING)

    if x_max <= x_min or y_max <= y_min:
        return None, None

    crop = frame[y_min:y_max, x_min:x_max]
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    square = np.full((side, side, 3), 128, dtype=np.uint8)
    y_off = (side - ch) // 2
    x_off = (side - cw) // 2
    square[y_off:y_off+ch, x_off:x_off+cw] = crop

    resized = cv2.resize(square, (IMG_SIZE, IMG_SIZE))
    return resized, (x_min, y_min, x_max, y_max)


def predict(model, crop_bgr, classes):
    """Run inference; return (label, confidence) or ('', 0.0)."""
    img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    probs = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx])


def smooth_prediction(history: collections.deque, label: str, confidence: float):
    """Majority-vote over the last N frames.

    Only adds to history when raw model confidence >= CONFIDENCE_THRESH.
    Only returns a label when the winner holds >= MIN_VOTE_RATIO of all slots
    (including None slots), preventing flickery low-support predictions.
    Returns (label_or_None, raw_confidence).
    """
    if confidence < CONFIDENCE_THRESH:
        history.append(None)
    else:
        history.append(label)

    valid = [x for x in history if x is not None]
    if not valid:
        return None, 0.0

    most_common, count = Counter(valid).most_common(1)[0]
    vote_ratio = count / len(history)   # fraction over full window (incl. Nones)

    # Suppress until enough frames agree
    if vote_ratio < MIN_VOTE_RATIO:
        return None, 0.0

    return most_common, confidence      # return raw model confidence, not vote_ratio


def draw_prediction_overlay(frame, label, confidence, hand_detected):
    h, w = frame.shape[:2]

    # Bottom banner
    banner_h = 90
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - banner_h), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    if not hand_detected:
        cv2.putText(frame, "No hand detected", (20, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL_GREY, 2)
        return

    if label is None:
        cv2.putText(frame, "Low confidence ...", (20, h - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, COL_GREY, 2)
        return

    display = label.upper()
    cv2.putText(frame, display, (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, COL_GREEN, 4)

    bar_x, bar_y, bar_w, bar_h2 = 20, h - 80, 200, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h2),
                  (60, 60, 60), -1)
    filled = int(bar_w * min(confidence, 1.0))
    bar_col = COL_GREEN if confidence >= CONFIDENCE_THRESH else COL_RED
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h2),
                  bar_col, -1)
    cv2.putText(frame, f"{confidence*100:.0f}%", (bar_x + bar_w + 8, bar_y + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_WHITE, 1)

    cv2.putText(frame, "Q=quit  R=reset", (w - 200, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_GREY, 1)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n=== Real-Time Sign Language Predictor ===")
    model, classes = load_resources()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    history = collections.deque(maxlen=SMOOTH_WINDOW)
    fps_time = time.time()
    frame_count = 0
    fps = 0                     # BUG FIX: persist last computed FPS across seconds
    last_printed_label = None   # tracks last terminal output to avoid spam

    print("Webcam running. Show a hand sign!\n  Q = quit  |  R = reset\n")
    print(f"{'─'*40}")
    print(f"  {'SIGN':<15} {'CONFIDENCE':>10}")
    print(f"{'─'*40}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_detected = False
        label, confidence = None, 0.0

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS,
                                   mp_draw.DrawingSpec(color=(0, 255, 100), thickness=2, circle_radius=3),
                                   mp_draw.DrawingSpec(color=(200, 200, 200), thickness=1))

            crop, bbox = get_hand_crop(frame, lm, h, w)
            if crop is not None and bbox is not None:
                hand_detected = True
                raw_label, raw_conf = predict(model, crop, classes)
                label, confidence = smooth_prediction(history, raw_label, raw_conf)

                # ── Terminal output: print only when prediction changes ──
                if label != last_printed_label:
                    if label is not None:
                        print(f"  {label.upper():<15} {confidence*100:>9.1f}%")
                    else:
                        print(f"  {'(low confidence)':<15}")
                    last_printed_label = label

                x1, y1, x2, y2 = bbox
                box_col = COL_GREEN if label else COL_RED
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)

                # Thumbnail
                thumb = cv2.resize(crop, (80, 80))
                frame[10:90, w-90:w-10] = thumb
                cv2.rectangle(frame, (w-92, 8), (w-8, 92), COL_BLUE, 2)

        else:
            history.append(None)
            if last_printed_label is not None:
                print(f"  {'(no hand)':<15}")
                last_printed_label = None

        # FPS counter — recompute once per second, persist value in between
        frame_count += 1
        if time.time() - fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_time = time.time()

        cv2.putText(frame, f"FPS: {fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_GREY, 1)

        draw_prediction_overlay(frame, label, confidence, hand_detected)
        cv2.imshow("Sign Language Translator", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            history.clear()
            last_printed_label = None
            print(f"{'─'*40}")
            print("[↺] Prediction history reset.")
            print(f"{'─'*40}")

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
