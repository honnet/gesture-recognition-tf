import p5 from 'p5';
import ml5 from 'ml5';

const sketch = (p) => {
  let model;
  let state = 'waiting'; // waiting, collecting, training, prediction
  let currentStroke = [];
  let isDrawing = false;

  // UI Elements
  const labelSelect = document.getElementById('label-select');
  const statusText = document.getElementById('status-text');
  const dataCountSpan = document.getElementById('data-count');
  const resultText = document.getElementById('result-text');
  const trainBtn = document.getElementById('train-btn');
  const saveBtn = document.getElementById('save-btn');

  // Constants
  const INPUT_POINTS = 50; // Resample gesture to 50 points
  const TOTAL_INPUTS = INPUT_POINTS * 2; // x and y for each point

  // Model Options
  const options = {
    inputs: TOTAL_INPUTS,
    outputs: 5, // 5 classes
    task: 'classification',
    debug: true
  };

  p.setup = () => {
    const canvas = p.createCanvas(600, 400);
    canvas.parent('canvas-container');
    p.background(0);

    // Initialize Model
    model = ml5.neuralNetwork(options);

    // Bind UI events
    trainBtn.addEventListener('click', trainModel);
    saveBtn.addEventListener('click', () => model.save());

    statusText.innerText = 'Ready to collect data';
  };

  p.draw = () => {
    if (isDrawing) {
      let x = p.mouseX;
      let y = p.mouseY;

      // Visual feedback
      p.stroke(255);
      p.strokeWeight(4);
      if (currentStroke.length > 0) {
        let prev = currentStroke[currentStroke.length - 1];
        p.line(prev.x, prev.y, x, y);
      }

      // Record data
      currentStroke.push({ x, y });
    }
  };

  p.mousePressed = () => {
    // Only start recording if clicking inside the canvas
    if (p.mouseX > 0 && p.mouseX < p.width && p.mouseY > 0 && p.mouseY < p.height) {
      isDrawing = true;
      currentStroke = [];
      p.background(0, 50);
      p.background(0);
      statusText.innerText = 'Recording...';
    }
  };

  p.mouseReleased = () => {
    if (isDrawing) {
      isDrawing = false;
      if (currentStroke.length > 5) {
        processGesture();
      }
      statusText.innerText = state === 'prediction' ? 'Predicting...' : 'Ready';
    }
  };

  function processGesture() {
    // 1. Resample to fixed number of points
    const resampled = resample(currentStroke, INPUT_POINTS);

    // 2. Normalize coordinates (Bounding Box & Scale Invariance)
    // Find min/max
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    resampled.forEach(pt => {
      minX = Math.min(minX, pt.x);
      minY = Math.min(minY, pt.y);
      maxX = Math.max(maxX, pt.x);
      maxY = Math.max(maxY, pt.y);
    });

    const w = maxX - minX;
    const h = maxY - minY;
    const maxRange = Math.max(w, h, 1); // Avoid division by zero

    // Normalize to 0-1 range preserving aspect ratio
    // We center the shape in the 0-1 box or just align top-left to 0,0?
    // "using the biggest range as 1" implies scaling.
    // Let's align minX, minY to 0,0 and scale by maxRange.

    const inputs = resampled.flatMap(pt => [
      (pt.x - minX) / maxRange,
      (pt.y - minY) / maxRange
    ]);

    if (state === 'prediction') {
      model.classify(inputs, gotResults);
    } else {
      // Add data
      const label = labelSelect.value;
      model.addData(inputs, { label });

      // Update UI
      const count = parseInt(dataCountSpan.innerText) + 1;
      dataCountSpan.innerText = count;

      // Draw the processed gesture in red to show what the model sees
      // We need to map the normalized points back to canvas for visualization
      drawDebugGesture(inputs, minX, minY, maxRange);
    }
  }

  function trainModel() {
    statusText.innerText = 'Training...';
    model.normalizeData();
    const trainingOptions = {
      epochs: 20,
      batchSize: 12
    };

    model.train(trainingOptions, whileTraining, finishedTraining);
  }

  function whileTraining(epoch, loss) {
    statusText.innerText = `Training: Epoch ${epoch}, Loss: ${loss.loss.toFixed(4)}`;
  }

  function finishedTraining() {
    statusText.innerText = 'Training Complete! Try drawing.';
    state = 'prediction';
    trainBtn.disabled = true;
    labelSelect.disabled = true;
  }

  function gotResults(error, results) {
    if (error) {
      console.error(error);
      return;
    }
    const label = results[0].label;
    let conf = results[0].confidence;
    if (conf === undefined) conf = results[0].score; // Fallback
    if (conf === undefined) conf = 0;

    const confidence = (conf * 100).toFixed(2);
    console.log('Result:', results[0]);
    console.log(`Recognized: ${label} (${confidence}%)`);
    resultText.innerText = `${label} (${confidence}%)`;
    statusText.innerText = `Recognized: ${label}`;
  }

  // --- Utilities ---

  function resample(points, n) {
    // Calculate total path length
    let totalLength = 0;
    for (let i = 1; i < points.length; i++) {
      let d = p.dist(points[i - 1].x, points[i - 1].y, points[i].x, points[i].y);
      totalLength += d;
    }

    const step = totalLength / (n - 1);
    let currentDist = 0;
    let newPoints = [points[0]];

    let i = 1;
    let lastPoint = points[0];

    // Generate n-2 intermediate points
    for (let j = 1; j < n - 1; j++) {
      let targetDist = j * step;

      while (currentDist + p.dist(lastPoint.x, lastPoint.y, points[i].x, points[i].y) < targetDist) {
        currentDist += p.dist(lastPoint.x, lastPoint.y, points[i].x, points[i].y);
        lastPoint = points[i];
        i++;
        if (i >= points.length) break; // Should not happen ideally
      }

      if (i < points.length) {
        let d = p.dist(lastPoint.x, lastPoint.y, points[i].x, points[i].y);
        let remaining = targetDist - currentDist;
        let t = remaining / d;
        let x = p.lerp(lastPoint.x, points[i].x, t);
        let y = p.lerp(lastPoint.y, points[i].y, t);
        newPoints.push({ x, y });
      }
    }

    newPoints.push(points[points.length - 1]);

    // Ensure exactly n points (handle floating point errors)
    while (newPoints.length < n) {
      newPoints.push(points[points.length - 1]);
    }

    return newPoints;
  }

  function drawDebugGesture(inputs, minX, minY, maxRange) {
    p.noFill();
    p.stroke(0, 255, 0, 100);
    p.strokeWeight(2);
    p.beginShape();

    for (let i = 0; i < inputs.length; i += 2) {
      const x = inputs[i] * maxRange + minX;
      const y = inputs[i + 1] * maxRange + minY;
      p.vertex(x, y);
    }
    p.endShape();

    // Draw points
    p.fill(0, 255, 0);
    p.noStroke();
    for (let i = 0; i < inputs.length; i += 2) {
      const x = inputs[i] * maxRange + minX;
      const y = inputs[i + 1] * maxRange + minY;
      p.circle(x, y, 4);
    }
  }
};

new p5(sketch);
