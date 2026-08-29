# ASL Sign Language Translator

This project is a Flask-based sign language recognition app that uses a trained TensorFlow/Keras model and OpenCV webcam input to detect hand signs in real time.

## Features

- Real-time webcam translation with a live camera feed
- Image upload prediction endpoint for testing single frames
- Sentence building with smoothing for more stable predictions
- Web UI for live translation and manual interaction

## Project Structure

- `realtime_translator.py` - Flask app and prediction pipeline
- `templates/index.html` - Frontend UI for live translation
- `sign_language_model.keras` - Trained model used by the app
- `best_model.keras` - Alternate saved model checkpoint
- `class_names.npy` - Class label names used for display
- `class_indices.npy` - Class-to-index mapping from training
- `sign/` - Project assets and supporting files
- `static/uploads/` - Upload location for test images or media

## Requirements

- Python 3.10+
- Flask
- TensorFlow
- OpenCV
- NumPy
- Pillow

## Installation

```bash
pip install flask tensorflow opencv-python numpy pillow
```

## Running the App

From the project folder, start the server with:

```bash
python realtime_translator.py
```

Then open the local Flask app in your browser, usually at `http://127.0.0.1:5000`.

## How It Works

The app captures webcam frames, isolates a region of interest for hand signs, preprocesses each frame into grayscale, and sends it through the trained model. Predictions are smoothed across several frames so the displayed sentence is more stable.

## Notes

- The webcam route uses the default system camera.
- The model expects grayscale 64x64 input.
- If predictions look unstable, make sure the hand stays inside the highlighted region in the video feed.