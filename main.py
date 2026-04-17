import cv2
import mediapipe as mp
import pyautogui
import util
import threading
import numpy as np
import time
from pynput.mouse import Button, Controller

# ---------------- Setup ---------------- #
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

mouse = Controller()
screen_width, screen_height = pyautogui.size()

prev_x, prev_y = pyautogui.position()
SMOOTHING = 5

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    max_num_hands=1
)
draw = mp.solutions.drawing_utils

latest_frame = None
processed_result = None
frame_lock = threading.Lock()
result_lock = threading.Lock()
running = True


# ---------------- Background detection thread ---------------- #
def detection_thread():
    global processed_result
    while running:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            continue
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        with result_lock:
            processed_result = result

t = threading.Thread(target=detection_thread, daemon=True)
t.start()


# ---------------- Mouse Control ---------------- #
HAND_X_MIN, HAND_X_MAX = 0.1, 0.9
HAND_Y_MIN, HAND_Y_MAX = 0.1, 0.9

def move_mouse(index_tip):
    global prev_x, prev_y
    x = np.interp(index_tip.x, [HAND_X_MIN, HAND_X_MAX], [0, screen_width])
    y = np.interp(index_tip.y, [HAND_Y_MIN, HAND_Y_MAX], [0, screen_height])
    x = max(0, min(screen_width - 1, x))
    y = max(0, min(screen_height - 1, y))
    smooth_x = prev_x + (x - prev_x) / SMOOTHING
    smooth_y = prev_y + (y - prev_y) / SMOOTHING
    mouse.position = (int(smooth_x), int(smooth_y))
    prev_x, prev_y = smooth_x, smooth_y

def stop_mouse():
    global prev_x, prev_y
    prev_x, prev_y = mouse.position


# ---------------- Click debounce ---------------- #
last_click_time = 0
CLICK_COOLDOWN = 0.5

def can_click():
    global last_click_time
    now = time.time()
    if now - last_click_time > CLICK_COOLDOWN:
        last_click_time = now
        return True
    return False


# ---------------- Scroll state ---------------- #
scroll_last_time = 0
SCROLL_COOLDOWN = 0.25
SCROLL_CLICKS   = 10

def can_scroll():
    global scroll_last_time
    now = time.time()
    if now - scroll_last_time > SCROLL_COOLDOWN:
        scroll_last_time = now
        return True
    return False


# ---------------- Screenshot debounce ---------------- #
last_screenshot_time = 0
SCREENSHOT_COOLDOWN = 1.5

def can_screenshot():
    global last_screenshot_time
    now = time.time()
    if now - last_screenshot_time > SCREENSHOT_COOLDOWN:
        last_screenshot_time = now
        return True
    return False


# ---------------- Gesture stability ---------------- #
prev_gesture = None
gesture_hold_count = 0
GESTURE_HOLD_FRAMES = 6


# ================================================================
#  GESTURE DEFINITIONS
# ================================================================
def finger_extended(lm, tip, pip):
    return lm[tip][1] < lm[pip][1]

def get_finger_states(lm):
    thumb  = lm[4][0] < lm[3][0]
    index  = finger_extended(lm, 8,  6)
    middle = finger_extended(lm, 12, 10)
    ring   = finger_extended(lm, 16, 14)
    pinky  = finger_extended(lm, 20, 18)
    return thumb, index, middle, ring, pinky

def is_fist(lm):
    _, index, middle, ring, pinky = get_finger_states(lm)
    return not index and not middle and not ring and not pinky

def is_open_hand(lm):
    thumb, index, middle, ring, pinky = get_finger_states(lm)
    return thumb and index and middle and ring and pinky

def is_index_only(lm):
    _, index, middle, ring, pinky = get_finger_states(lm)
    return index and not middle and not ring and not pinky

def is_two_fingers(lm):
    _, index, middle, ring, pinky = get_finger_states(lm)
    return index and middle and not ring and not pinky

def is_three_fingers(lm):
    _, index, middle, ring, pinky = get_finger_states(lm)
    return index and middle and ring and not pinky

def is_four_fingers(lm):
    thumb, index, middle, ring, pinky = get_finger_states(lm)
    return index and middle and ring and pinky and not thumb

def is_ok_sign(lm):
    thumb_index_dist = util.get_distance([lm[4], lm[8]])
    _, _, middle, ring, pinky = get_finger_states(lm)
    return thumb_index_dist < 40 and middle and ring and pinky

def is_pinky_only(lm):
    _, index, middle, ring, pinky = get_finger_states(lm)
    return not index and not middle and not ring and pinky


# ================================================================
#  MAIN GESTURE DETECTION
# ================================================================
def detect_gesture(frame, lm, processed):
    global prev_gesture, gesture_hold_count

    if len(lm) < 21:
        return

    hand = processed.multi_hand_landmarks[0]
    index_tip = hand.landmark[mpHands.HandLandmark.INDEX_FINGER_TIP]

    def show(text, color):
        cv2.putText(frame, text, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Identify current gesture
    if is_fist(lm):
        gesture = "fist"
    elif is_ok_sign(lm):
        gesture = "ok"
    elif is_pinky_only(lm):
        gesture = "pinky"
    elif is_four_fingers(lm):
        gesture = "four"
    elif is_three_fingers(lm):
        gesture = "three"
    elif is_two_fingers(lm):
        gesture = "two"
    elif is_index_only(lm):
        gesture = "index"
    elif is_open_hand(lm):
        gesture = "open"
    else:
        gesture = "none"

    # Stability counter — must hold same gesture for N frames
    if gesture == prev_gesture:
        gesture_hold_count += 1
    else:
        gesture_hold_count = 0
        prev_gesture = gesture

    stable = gesture_hold_count >= GESTURE_HOLD_FRAMES

    # Execute gestures
    if gesture == "fist":
        stop_mouse()
        show("Mouse Stopped", (100, 100, 100))

    elif gesture == "ok":
        if stable and can_scroll():
            pyautogui.scroll(SCROLL_CLICKS)
        show("Scroll Up", (0, 255, 180))

    elif gesture == "pinky":
        if stable and can_scroll():
            pyautogui.scroll(-SCROLL_CLICKS)
        show("Scroll Down", (0, 150, 255))

    elif gesture == "four":
        if stable and can_screenshot():
            screenshot = pyautogui.screenshot()
            filename = f"screenshot_{int(time.time())}.png"
            screenshot.save(filename)
        show("Screenshot!", (255, 0, 255))

    elif gesture == "three":
        if stable and can_click():
            pyautogui.doubleClick()
        show("Double Click", (255, 200, 0))

    elif gesture == "two":
        if stable and can_click():
            mouse.click(Button.right)
        show("Right Click", (0, 80, 255))

    elif gesture == "index":
        if stable and can_click():
            mouse.click(Button.left)
        show("Left Click", (0, 220, 60))

    elif gesture == "open":
        move_mouse(index_tip)
        show("Mouse Move", (0, 220, 220))

    else:
        show("...", (180, 180, 180))


# ---------------- Main Loop ---------------- #
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    with frame_lock:
        latest_frame = frame.copy()

    with result_lock:
        processed = processed_result

    lm_list = []
    hand_detected = False

    if processed and processed.multi_hand_landmarks:
        hand_detected = True
        hand_landmarks = processed.multi_hand_landmarks[0]
        draw.draw_landmarks(frame, hand_landmarks, mpHands.HAND_CONNECTIONS)
        for lm in hand_landmarks.landmark:
            lm_list.append((lm.x, lm.y))
        detect_gesture(frame, lm_list, processed)

    if not hand_detected:
        overlay = frame.copy()
        cv2.rectangle(overlay, (30, 20), (430, 75), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, "Hand Not Visible", (45, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Virtual Mouse", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

running = False
cap.release()
cv2.destroyAllWindows()