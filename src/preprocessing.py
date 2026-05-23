import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
import os

def generate_synthetic_yield(df):
    """
    Generates a synthetic 'yield' column based on environmental features
    since the original dataset only contains classification labels.
    Formula: Base yield + contributions from N, P, K, rainfall + noise.
    """
    np.random.seed(42) # For reproducibility
    
    # Base yield
    base_yield = 50.0
    
    # Feature contributions
    # Assuming optimal N, P, K and rainfall contribute positively
    # We will use simple linear combination for synthetic generation
    n_eff = df['N'] * 0.2
    p_eff = df['P'] * 0.15
    k_eff = df['K'] * 0.15
    rain_eff = df['rainfall'] * 0.05
    
    # Add random Gaussian noise
    noise = np.random.normal(0, 5, len(df))
    
    synthetic_yield = base_yield + n_eff + p_eff + k_eff + rain_eff + noise
    
    # Ensure yield is strictly positive
    synthetic_yield = np.maximum(synthetic_yield, 10.0)
    return synthetic_yield

def preprocess_data():
    data_path = '../data/Crop_recommendation.csv'
    if not os.path.exists(data_path):
        data_path = 'data/Crop_recommendation.csv'
        
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # 1. Missing Value Imputation
    # Although this dataset typically doesn't have missing values, 
    # we implement it to satisfy requirements.
    print("Handling missing values...")
    num_cols = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    cat_cols = ['label']
    
    imputer = SimpleImputer(strategy='mean')
    df[num_cols] = imputer.fit_transform(df[num_cols])
    
    # 2. Add Synthetic Yield
    print("Generating synthetic yield...")
    df['yield'] = generate_synthetic_yield(df)
    
    # Save the dataset with yield before scaling, as we might need raw values for interpretation
    df.to_csv('data/Crop_processed_raw.csv', index=False)
    
    # 3. Feature Scaling
    print("Scaling features...")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[num_cols])
    
    # Create a DataFrame for scaled features
    df_scaled = pd.DataFrame(scaled_features, columns=num_cols)
    df_scaled['yield'] = df['yield']
    df_scaled['label'] = df['label']
    
    # 4. Save Artifacts
    print("Saving processed data and scaler...")
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.joblib')
    
    df_scaled.to_csv('data/Crop_processed_scaled.csv', index=False)
    
    # 5. Generate Data Dictionary
    generate_data_dictionary()
    print("Preprocessing completed successfully.")

def generate_data_dictionary():
    markdown_content = """# Data Dictionary

## Original Features
| Feature | Type | Description |
|---------|------|-------------|
| N | Numeric | Ratio of Nitrogen content in soil |
| P | Numeric | Ratio of Phosphorous content in soil |
| K | Numeric | Ratio of Potassium content in soil |
| temperature | Numeric | Temperature in degree Celsius |
| humidity | Numeric | Relative humidity in % |
| ph | Numeric | pH value of the soil |
| rainfall | Numeric | Rainfall in mm |
| label | Categorical | Target Crop Name |

## Synthetic Features
| Feature | Type | Description |
|---------|------|-------------|
| yield | Numeric | Synthetically generated crop yield (for regression analysis) |

## Processed Files
- `Crop_processed_raw.csv`: Data with missing values imputed and synthetic yield added.
- `Crop_processed_scaled.csv`: Data with numerical features scaled using StandardScaler (used for model training).
"""
    with open('data/data_dictionary.md', 'w') as f:
        f.write(markdown_content)

if __name__ == "__main__":
    preprocess_data()
