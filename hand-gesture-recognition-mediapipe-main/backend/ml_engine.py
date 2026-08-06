import cv2 as cv
import numpy as np
import mediapipe as mp
import copy
import itertools
from collections import deque, Counter
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from model.keypoint_classifier.keypoint_classifier import KeyPointClassifier
GESTURE_LABELS = {
    0: "Open",
    1: "Close",
    2: "Pointer",
    3: "OK"
}

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

keypoint_classifier = KeyPointClassifier()

history_length = 10
gesture_history = deque(maxlen=history_length)


def predict_gesture(image):
    image = cv.flip(image, 1)
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if not results.multi_hand_landmarks:
        return {
            "gesture": "No Hand",
            "stable_gesture": "No Hand"
        }

    hand_landmarks = results.multi_hand_landmarks[0]

    landmarks = calc_landmark_list(image, hand_landmarks)
    processed = preprocess_landmarks(landmarks)

    gesture_id = keypoint_classifier(processed)

    gesture_history.append(gesture_id)

    # stability logic
    if len(gesture_history) < 5:
        stable = gesture_id
    else:
        stable = Counter(gesture_history).most_common(1)[0][0]

    return {
    "gesture": GESTURE_LABELS.get(gesture_id, "Unknown"),
    "stable_gesture": GESTURE_LABELS.get(stable, "Unknown")
}


def calc_landmark_list(image, landmarks):
    h, w = image.shape[:2]

    return [
        [
            min(int(lm.x * w), w - 1),
            min(int(lm.y * h), h - 1)
        ]
        for lm in landmarks.landmark
    ]


def preprocess_landmarks(landmarks):
    temp = copy.deepcopy(landmarks)

    base_x, base_y = temp[0]

    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y

    flat = list(itertools.chain.from_iterable(temp))

    max_val = max(map(abs, flat)) or 1

    return [x / max_val for x in flat]