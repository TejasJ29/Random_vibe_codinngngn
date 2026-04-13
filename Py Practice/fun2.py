import cv2
import mediapipe as mp
import math
import os

# Load images
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
x_path = os.path.join(BASE_DIR, "mon.jpg")  # replace with your image path
y_path = os.path.join(BASE_DIR, "images.jpeg")  # replace with your image path

x_image = cv2.imread(x_path)
y_image = cv2.imread(y_path)

if x_image is None:
    raise FileNotFoundError(f"Could not load image: {x_path}")
if y_image is None:
    raise FileNotFoundError(f"Could not load image: {y_path}")

# Resize images for display
x_image = cv2.resize(x_image, (200, 200))
y_image = cv2.resize(y_image, (200, 200))

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Finger tip landmarks (index, middle, ring, pinky)
tip_ids = [8, 12, 16, 20]

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror image
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    finger_status = []

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm_list = []
        for id, lm in enumerate(hand.landmark):
            h, w, c = frame.shape
            lm_list.append((int(lm.x * w), int(lm.y * h)))

        # Check which fingers are up
        for tip_id in tip_ids:
            if lm_list[tip_id][1] < lm_list[tip_id - 2][1]:  # tip above lower joint
                finger_status.append(1)
            else:
                finger_status.append(0)

        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        # Display image based on finger (only when we have all 4 finger states)
        if len(finger_status) == 4:
            if finger_status[0] == 1 and sum(finger_status[1:]) == 0:
                # Only index finger up
                frame[0:200, 0:200] = x_image
            elif finger_status[1] == 1 and (finger_status[0] + finger_status[2] + finger_status[3]) == 0:
                # Only middle finger up
                frame[0:200, 0:200] = y_image

    cv2.imshow("Finger Image Display", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
