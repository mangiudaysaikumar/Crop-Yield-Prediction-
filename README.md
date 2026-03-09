# Hybrid Crop Yield Predictor

This is a complete, full-stack machine learning application designed to predict crop yields (specifically Maize and Irish Potato) using a hybrid approach simulating tabular, spatial, and temporal data streams. The project features a modern, ultra-responsive web interface powered by FastAPI, PyTorch, and vanilla web technologies.

## Features

- **Hybrid AI Architecture**: Simulates the fusion of Agronomic Tabular Data (Fertilizer, pH), Spatial Data (Earth Engine), and Temporal Data (Weather time-series).
- **FastAPI Backend**: Robust, high-performance Python backend serving the PyTorch model.
- **Modern User Interface**: A "Bento Box" style glassmorphic interface, heavily optimized for responsiveness and iOS-like aesthetics.
- **Dynamic Data Visualization**: Uses Chart.js to render real-time feature impacts, weather trends, and modality influence without frame-drops.

## Screenshots

### Parameter Input (Empty State)
![Empty State](assets/ui_empty.png)

### Prediction Analysis (Results State)
![Results State](assets/ui_results.png)

## Installation & Setup

1. **Clone the repository** (or download the source code):
   ```bash
   git clone <your-repo-url>
   cd "Crop Yield Prediction MiniProject"
   ```

2. **Create a virtual environment (Optional but recommended)**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**:
   ```bash
   python3 app.py
   ```
   The application will start on `http://0.0.0.0:8080`.

## Project Structure

- `app.py`: FastAPI server handling routes, static file serving, and the AI inference endpoints.
- `model.py`: PyTorch neural network architecture defining the Tabular, Spatial, Temporal components and the Fusion layer.
- `train.py`: Script to train the PyTorch model and save checkpoints.
- `dataset.py`: PyTorch Dataset handlers.
- `static/`: Contains the CSS (`style.css`) and JavaScript (`main.js`) powering the frontend.
- `templates/`: Contains the base `index.html`.
- `checkpoints/`: Stores the trained model `.pth` and `scaler.pkl`.
- `assets/`: Contains images and screenshots for documentation.

## Running Inference
Adjust the sliders for Historical Yield, Fertilizer, Soil pH, Radiation, and Precipitation, then select a crop type and click **Predict Crop Yield**. The AI will return the predicted yield along with confidence accuracy metrics.
