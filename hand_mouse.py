import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time

# ================= CONFIG =================
SMOOTHING = 8
CLICK_DIST = 30
DRAG_DIST = 25
CLICK_DELAY = 0.25
DOUBLE_CLICK_TIME = 0.35
DRAG_HOLD_TIME = 0.4
CAM_INDEX = 0
# =========================================

# Screen size & state variables
screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0, 0
last_click_time = 0
last_left_click_time = 0
dragging = False
drag_start_time = 0

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(CAM_INDEX)

# Create window and keep it always on top
cv2.namedWindow("Hand Mouse Control (Smooth + Double Click)", cv2.WINDOW_NORMAL)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    # Process hand landmarks
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            # Key points
            ix, iy = int(lm[8].x * w), int(lm[8].y * h)   # Index finger
            tx, ty = int(lm[4].x * w), int(lm[4].y * h)   # Thumb
            mx, my = int(lm[12].x * w), int(lm[12].y * h) # Middle finger

            # Map to screen
            target_x = np.interp(ix, (0, w), (0, screen_w))
            target_y = np.interp(iy, (0, h), (0, screen_h))

            # Smooth mouse move
            curr_x = prev_x + (target_x - prev_x) / SMOOTHING
            curr_y = prev_y + (target_y - prev_y) / SMOOTHING
            pyautogui.moveTo(curr_x, curr_y)
            prev_x, prev_y = curr_x, curr_y

            # Distances for gestures
            thumb_index = math.hypot(ix - tx, iy - ty)
            index_middle = math.hypot(ix - mx, iy - my)
            now = time.time()

            # ===== DRAG & DROP =====
            if thumb_index < DRAG_DIST:
                if not dragging:
                    if drag_start_time == 0:
                        drag_start_time = now
                    elif now - drag_start_time > DRAG_HOLD_TIME:
                        pyautogui.mouseDown()
                        dragging = True
            else:
                drag_start_time = 0
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            # ===== LEFT / DOUBLE CLICK =====
            if thumb_index < CLICK_DIST and not dragging and now - last_click_time > CLICK_DELAY:
                if now - last_left_click_time < DOUBLE_CLICK_TIME:
                    pyautogui.doubleClick()
                    last_left_click_time = 0
                else:
                    pyautogui.click()
                    last_left_click_time = now
                last_click_time = now

            # ===== RIGHT CLICK =====
            if index_middle < CLICK_DIST and now - last_click_time > CLICK_DELAY:
                pyautogui.rightClick()
                last_click_time = now

            # Draw hand landmarks
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show webcam window
    cv2.imshow("Hand Mouse Control (Smooth + Double Click)", img)
    cv2.setWindowProperty(
        "Hand Mouse Control (Smooth + Double Click)",
        cv2.WND_PROP_TOPMOST,
        1
    )

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()