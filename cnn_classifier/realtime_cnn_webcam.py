import os
import time
import argparse
import collections
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import load_model
import warnings

# Suppress warnings from absl and google.protobuf
warnings.filterwarnings('ignore', category=UserWarning, module='absl')
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')

# Argument parser for configuration options
parser = argparse.ArgumentParser(description='Real-time hand gesture recognition')
parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
parser.add_argument('--model', type=str, default='smnist.h5', help='Path to the trained model (default: smnist.h5)')
parser.add_argument('--cooldown', type=float, default=0.5, help='Cooldown period between predictions in seconds (default: 0.5)')
args = parser.parse_args()

# Load the trained model
if not os.path.exists(args.model):
    raise FileNotFoundError(f"Model file '{args.model}' not found.")
model = load_model(args.model)

# Initialize Mediapipe and OpenCV
mphands = mp.solutions.hands
hands = mphands.Hands()
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(args.camera)

# Define variables
letterpred = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']
cooldown_period = args.cooldown
last_prediction_time = 0
prediction_history = collections.deque(maxlen=5)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture image from camera.")
        break

    # Convert the frame to RGB
    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(framergb)
    hand_landmarks = result.multi_hand_landmarks

    if hand_landmarks:
        for handLMs in hand_landmarks:
            x_max, y_max = 0, 0
            x_min, y_min = frame.shape[1], frame.shape[0]
            for lm in handLMs.landmark:
                x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                x_max, y_max = max(x_max, x), max(y_max, y)
                x_min, y_min = min(x_min, x), min(y_min, y)
            y_min, y_max = max(0, y_min - 20), min(frame.shape[0], y_max + 20)
            x_min, x_max = max(0, x_min - 20), min(frame.shape[1], x_max + 20)

            # Extract and preprocess the hand region
            hand_img = frame[y_min:y_max, x_min:x_max]
            hand_img = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
            hand_img = cv2.resize(hand_img, (28, 28))
            hand_img = hand_img / 255.0
            hand_img = hand_img.reshape(1, 28, 28, 1)

            # Predict the gesture if cooldown period has passed
            current_time = time.time()
            if current_time - last_prediction_time > cooldown_period:
                prediction = model.predict(hand_img)
                predarray = np.array(prediction[0])
                letter_prediction_dict = {letterpred[i]: predarray[i] for i in range(len(letterpred))}
                predicted_char = max(letter_prediction_dict, key=letter_prediction_dict.get)
                confidence = 100 * letter_prediction_dict[predicted_char]

                # Update prediction history
                prediction_history.append(predicted_char)
                most_common_prediction = collections.Counter(prediction_history).most_common(1)[0][0]

                # Display the prediction on the frame
                cv2.putText(frame, f'Predicted: {most_common_prediction} ({confidence:.2f}%)', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

                # Display the prediction in the terminal
                print(f'Predicted: {most_common_prediction} with confidence: {confidence:.2f}%')

                last_prediction_time = current_time

    # Display additional information
    fps = cap.get(cv2.CAP_PROP_FPS)
    cv2.putText(frame, f'FPS: {fps:.2f}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f'Hands detected: {len(hand_landmarks) if hand_landmarks else 0}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
        break

cap.release()
cv2.destroyAllWindows()