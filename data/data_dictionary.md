# Data Dictionary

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
