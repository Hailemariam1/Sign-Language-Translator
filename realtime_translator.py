"""
ASL Sign Language Detector - Fully Corrected
Proper grayscale conversion for model predictions
"""

import os
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
from tensorflow.keras.models import load_model
from flask import Flask, render_template, request, jsonify, Response
import logging
import time
from collections import deque, Counter

# Setup
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Config
MODEL_PATH = "sign_language_model.keras"
CLASS_NAMES_PATH = "class_names.npy"
IMG_SIZE = 64
CONFIDENCE_THRESH = 0.3

# Global vars
model = None
class_names = []
camera = None
current_pred = "?"
current_conf = 0.0
sentence = []
pred_buffer = deque(maxlen=5)
stable_label = ""
stable_start = 0

# Load model
try:
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        logger.info("Model loaded")
    if os.path.exists(CLASS_NAMES_PATH):
        class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True)
        logger.info(f"Classes loaded: {len(class_names)}")
except Exception as e:
    logger.error(f"Error loading model: {e}")

def preprocess_for_model(img):
    """Convert to grayscale, resize, normalize, add dims"""
    # Convert BGR or RGB to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    # Improve contrast
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    gray = cv2.equalizeHist(gray)
    # Resize
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    # Normalize
    gray = gray.astype('float32') / 255.0
    # Add channel and batch dims: (1, IMG_SIZE, IMG_SIZE, 1)
    return np.expand_dims(np.expand_dims(gray, axis=-1), axis=0)

def predict(img_array):
    """Make prediction from image array"""
    if model is None or len(class_names) == 0:
        return "No Model", 0.0, []
    try:
        proc_img = preprocess_for_model(img_array)
        preds = model.predict(proc_img, verbose=0)[0]
        top_idx = np.argsort(preds)[-3:][::-1]
        top_preds = [(class_names[i], float(preds[i])) for i in top_idx]
        best_idx = top_idx[0]
        confidence = float(preds[best_idx])
        pred_class = class_names[best_idx]

        if confidence < CONFIDENCE_THRESH:
            return "Low Conf", confidence, top_preds

        display = {'space': ' ', 'del': '⌫', 'nothing': '?'}.get(pred_class, pred_class.upper())
        return display, confidence, top_preds

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return "Error", 0.0, []

def gen_frames():
    """Generate webcam frames"""
    global camera, current_pred, current_conf, sentence, stable_label, stable_start, pred_buffer
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        success, frame = camera.read()
        if not success:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # ROI in center
        size = min(h, w) - 100
        size = max(200, min(size, min(h, w)))
        x = (w - size) // 2
        y = (h - size) // 2

        # Draw ROI
        cv2.rectangle(frame, (x, y), (x+size, y+size), (0,255,0), 2)
        cv2.putText(frame, "HAND HERE", (x+10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        roi = frame[y:y+size, x:x+size]
        if roi.size > 0:
            # Predict using proper grayscale preprocessing
            pred_class, confidence, _ = predict(roi)
            current_pred = pred_class
            current_conf = confidence

            # Smoothing
            if confidence >= CONFIDENCE_THRESH and pred_class not in ["Low Conf", "?", "⌫"]:
                pred_buffer.append(pred_class)
                if pred_buffer:
                    smoothed = Counter(pred_buffer).most_common(1)[0][0]
                    now = time.time()
                    if smoothed == stable_label:
                        if now - stable_start >= 1.5 and smoothed not in [" ", "⌫"]:
                            sentence.append(smoothed)
                            stable_start = now
                    else:
                        stable_label = smoothed
                        stable_start = now
            else:
                pred_buffer.clear()

        # Draw prediction & sentence
        cv2.putText(frame, f"Sign: {current_pred}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"Conf: {current_conf:.2f}", (30,90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        sent_text = " ".join(sentence[-10:])
        cv2.rectangle(frame, (0, h-40), (w,h), (0,0,0), -1)
        cv2.putText(frame, f"Sent: {sent_text}", (10,h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict_upload():
    try:
        if 'image' not in request.files:
            return jsonify({'error':'No image'}), 400
        file = request.files['image']
        img = Image.open(BytesIO(file.read()))
        img_array = np.array(img)
        pred_class, confidence, top_preds = predict(img_array)
        return jsonify({
            'predicted_class': pred_class,
            'confidence': float(confidence),
            'top_predictions':[{'class':c,'confidence':float(conf)} for c,conf in top_preds]
        })
    except Exception as e:
        logger.error(f"Upload prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_status')
def get_status():
    global current_pred, current_conf, sentence
    return jsonify({'prediction': current_pred, 'confidence': current_conf, 'sentence': ' '.join(sentence)})

@app.route('/add_word', methods=['POST'])
def add_word():
    global sentence
    data = request.json
    word = data.get('word', current_pred)
    if word == ' ':
        sentence.append(' ')
    elif word == '⌫' and sentence:
        sentence.pop()
    elif word not in ["Low Conf","?","⌫"]:
        sentence.append(word)
    return jsonify({'sentence':' '.join(sentence)})

@app.route('/clear', methods=['POST'])
def clear():
    global sentence
    sentence = []
    return jsonify({'success': True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)