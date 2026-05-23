# Smart Agriculture Decision Support System

## Overview
This repository contains a multi-model agricultural intelligence system designed to provide coherent, actionable intelligence for farm managers and agronomists. It integrates three core machine learning models into a unified decision support platform, accessed through a Tkinter Graphical User Interface.

## System Architecture

```mermaid
graph TD;
    A[Raw Data: Crop_recommendation.csv] --> B[Data Preprocessing];
    B -->|Imputation & Scaling| C[Processed Features];
    B -->|Synthetic Generation| D[Synthetic Yield];
    
    C --> E[Decision Tree Classifier];
    C --> F[KMeans Clustering];
    C & D --> G[Linear Regression];
    
    E -->|Crop Prediction| H[GUI Interface];
    F -->|Soil Segmentation| H;
    G -->|Yield Prediction| H;
    
    H --> I[End User];
```

## Installation and Execution

1. **Prerequisites**: Ensure you have Python 3.8+ installed.
2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Data Preprocessing**:
   Execute the data engineering layer to generate synthetic yield and scale features.
   ```bash
   python src/preprocessing.py
   ```
4. **Model Training**:
   Train the core algorithmic modules and serialize them.
   ```bash
   python src/models.py
   ```
5. **Run the Application**:
   Launch the Graphical User Interface to interact with the models.
   ```bash
   python src/gui.py
   ```

## Algorithmic Rationale

- **Decision Tree Classification**: Used for recommending crop types based on soil and environmental features. Chosen for its interpretability and ability to extract non-linear decision rules, allowing agronomists to understand feature importance (e.g., Rainfall vs. Humidity).
- **KMeans Clustering**: Used for segmenting soil profiles into distinct zones. This helps in identifying homogeneous farming zones that require similar nutrient management strategies.
- **Linear Regression**: Utilized for predicting crop yield based on environmental variables. It provides a baseline, highly interpretable quantitative output with clear confidence bounds.

## Quantitative Performance Summary

| Model | Metric | Value |
|-------|--------|-------|
| Decision Tree | Accuracy | 98.64% |
| Decision Tree | Precision | 98.68% |
| Decision Tree | Recall | 98.64% |
| KMeans Clustering | Silhouette Score | 0.2925 |
| Linear Regression | RMSE | 4.9154 |
| Linear Regression | MAE | 3.8455 |
| Linear Regression | R² Score | 0.8630 |

## Future Work
1. **IoT Sensor Integration**: Real-time continuous streaming of soil moisture, NPK levels, and microclimate data from field sensors to dynamically update model predictions and trigger localized irrigation protocols.
2. **Satellite Imagery Fusion**: Enhancing the feature space by incorporating multi-spectral satellite imagery (like NDVI from Sentinel-2) to improve spatial resolution and incorporate crop health indicators directly into the predictive pipeline.

## License
MIT License. See `LICENSE` for more information.
