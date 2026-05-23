import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report
from sklearn.metrics import silhouette_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Ensure results directory exists
os.makedirs('../results', exist_ok=True)
os.makedirs('results', exist_ok=True)

def load_data():
    data_path = 'data/Crop_processed_scaled.csv'
    if not os.path.exists(data_path):
        data_path = '../data/Crop_processed_scaled.csv'
    return pd.read_csv(data_path)

def train_decision_tree(df, features):
    print("Training Decision Tree Classifier...")
    X = df[features]
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    dt = DecisionTreeClassifier(random_state=42, max_depth=10)
    dt.fit(X_train, y_train)
    
    y_pred = dt.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"DT Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}")
    
    # Feature Importance Plot
    importance = dt.feature_importances_
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=importance, y=features, hue=features, palette='viridis', legend=False)
    plt.title('Decision Tree Feature Importance\n(Higher values indicate greater influence on crop type)', fontsize=14, pad=15)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Features', fontsize=12)
    # Add data labels
    for i, v in enumerate(importance):
        ax.text(v + 0.01, i, f"{v:.3f}", va='center', fontsize=10)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/dt_feature_importance.png')
    plt.close()
    
    joblib.dump(dt, 'models/decision_tree.joblib')
    return {'accuracy': acc, 'precision': prec, 'recall': rec}

def train_clustering(df, features):
    print("Training KMeans Clustering (Soil Segmentation)...")
    # For soil segmentation, we'll use N, P, K, ph, humidity, temperature, rainfall
    X = df[features]
    
    # We choose k=5 clusters arbitrarily for segmentation
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)
    
    sil_score = silhouette_score(X, clusters)
    print(f"Silhouette Score: {sil_score:.4f}")
    
    # Scatter plot of first two PCA components (or just two features like N and P)
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=df['N'], y=df['P'], hue=clusters, palette='Set1', legend='full', s=60, alpha=0.8)
    plt.title('Soil Profile Segmentation Clusters (N vs P)\n(Clusters represent homogeneous farming zones)', fontsize=14, pad=15)
    plt.xlabel('Nitrogen (N) Content (Scaled)', fontsize=12)
    plt.ylabel('Phosphorous (P) Content (Scaled)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('results/kmeans_clusters.png')
    plt.close()
    
    joblib.dump(kmeans, 'models/kmeans_clustering.joblib')
    return {'silhouette_score': sil_score}

def train_linear_regression(df, features):
    print("Training Linear Regression...")
    X = df[features]
    y = df['yield']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    
    y_pred = lr.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"LR RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")
    
    # Residual Plot
    residuals = y_test - y_pred
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_pred, y=residuals, color='blue', alpha=0.6, s=50)
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.title('Linear Regression Residuals for Yield Prediction\n(Symmetrical distribution indicates a reliable model fit)', fontsize=14, pad=15)
    plt.xlabel('Predicted Yield', fontsize=12)
    plt.ylabel('Residuals (Actual - Predicted)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig('results/lr_residuals.png')
    plt.close()
    
    joblib.dump(lr, 'models/linear_regression.joblib')
    return {'rmse': rmse, 'mae': mae, 'r2': r2}

def main():
    df = load_data()
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    metrics = {}
    metrics['Decision Tree'] = train_decision_tree(df, features)
    metrics['KMeans Clustering'] = train_clustering(df, features)
    metrics['Linear Regression'] = train_linear_regression(df, features)
    
    # Save metrics
    with open('results/metrics.txt', 'w') as f:
        for model, res in metrics.items():
            f.write(f"{model}:\n")
            for k, v in res.items():
                f.write(f"  {k}: {v:.4f}\n")
            f.write("\n")
            
    print("All models trained and saved successfully.")

if __name__ == "__main__":
    main()
