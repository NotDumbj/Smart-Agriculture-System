import joblib
import os
import pandas as pd
from PIL import Image

def load_artifacts():
    """
    Loads the trained models and scaler from the models directory.
    """
    models_dir = 'models'
    if not os.path.exists(models_dir):
        models_dir = '../models'
        
    scaler = joblib.load(os.path.join(models_dir, 'scaler.joblib'))
    dt_model = joblib.load(os.path.join(models_dir, 'decision_tree.joblib'))
    kmeans_model = joblib.load(os.path.join(models_dir, 'kmeans_clustering.joblib'))
    lr_model = joblib.load(os.path.join(models_dir, 'linear_regression.joblib'))
    
    return scaler, dt_model, kmeans_model, lr_model

def predict_all(scaler, dt_model, kmeans_model, lr_model, input_dict):
    """
    Takes input dictionary, scales features, and runs predictions.
    """
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Create a DataFrame for the single row
    input_df = pd.DataFrame([input_dict], columns=features)
    
    # Scale features
    scaled_features = scaler.transform(input_df)
    scaled_df = pd.DataFrame(scaled_features, columns=features)
    
    # Predict
    crop = dt_model.predict(scaled_df)[0]
    cluster = kmeans_model.predict(scaled_df)[0]
    yield_pred = lr_model.predict(scaled_df)[0]
    
    return crop, cluster, yield_pred
