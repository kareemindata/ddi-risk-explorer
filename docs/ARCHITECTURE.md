# System Architecture

## Overview
The system consists of:
1. Data pipeline
2. Model training pipeline
3. Inference service
4. Demo frontend

## Data Flow
Dataset → Preprocessing → Graph Construction → Model → Predictions

## Components

### 1. Data Pipeline
- Load DrugBank / dataset
- Clean and normalize
- Generate graph structure

### 2. Training Pipeline
- GNN model (PyTorch Geometric)
- Training script
- Validation loop
- Save checkpoints

### 3. Inference Pipeline
- Load trained model
- Accept drug pair
- Convert to graph input
- Output prediction

### 4. Backend (FastAPI)
Endpoints:
- `/predict`
- `/health`
- `/batch` (optional)

### 5. Frontend (Gradio)
- Input form
- Results display

## Deployment
- Docker container
- Local or cloud hosting

## Future Extensions
- Explainability (attention weights, feature importance)
- Calibration
- Batch processing UI
