# Gesture Recognition with ml5.js

A web interface for training and recognizing gestures using ml5.js and p5.js.
Designed to be easily portable to embedded systems by using a simple coordinate-based neural network.

## Features
- **Data Collection**: Record mouse gestures (simulating accelerometer/touch input).
- **Resampling**: Automatically resamples gestures to 50 points for consistent input.
- **Training**: Train a neural network in the browser.
- **Inference**: Real-time recognition of drawn gestures.

## Setup

1. Install dependencies:
   ```bash
   npm install
   ```

2. Start the development server:
   ```bash
   npm run dev
   ```

3. Open the URL shown in the terminal (usually `http://localhost:5173`).

## Usage

1. **Select Label**: Choose the gesture you want to record (e.g., "Circle") from the dropdown.
2. **Record**: Hold **SPACEBAR** and draw the gesture on the black canvas. Release space to finish.
   - You will see the raw stroke (white) and the resampled input (green dots).
3. **Repeat**: Record at least 10-20 examples for each gesture class.
4. **Train**: Click "Train Model". Watch the loss decrease.
5. **Test**: Once trained, draw a gesture (hold space). The result will appear in the status panel.
