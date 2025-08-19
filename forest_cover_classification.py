import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import gzip

# Define column names based on the dataset description
quantitative_cols = [
    'Elevation', 'Aspect', 'Slope', 'Horizontal_Distance_To_Hydrology',
    'Vertical_Distance_To_Hydrology', 'Horizontal_Distance_To_Roadways',
    'Hillshade_9am', 'Hillshade_Noon', 'Hillshade_3pm',
    'Horizontal_Distance_To_Fire_Points'
]

wilderness_areas = [f'Wilderness_Area_{i}' for i in range(1, 5)]
soil_types = [f'Soil_Type_{i}' for i in range(1, 41)]
all_columns = quantitative_cols + wilderness_areas + soil_types + ['Cover_Type']

# Load the data
def load_data(file_path):
    print("Loading data...")
    with gzip.open(file_path, 'rt') as f:
        df = pd.read_csv(f, header=None, names=all_columns)
    return df

# Preprocess the data
def preprocess_data(df):
    print("Preprocessing data...")
    
    # Split features and target
    X = df.drop('Cover_Type', axis=1)
    y = df['Cover_Type']
    
    # Adjust class labels to start from 0 instead of 1
    y = y - 1
    
    # Scale quantitative features
    scaler = StandardScaler()
    X[quantitative_cols] = scaler.fit_transform(X[quantitative_cols])
    
    return X, y

# Train and evaluate models
def train_and_evaluate(X, y):
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train Random Forest
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    # Train XGBoost
    print("\nTraining XGBoost...")
    xgb_model = xgb.XGBClassifier(random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    
    return {
        'rf': (rf_model, rf_pred),
        'xgb': (xgb_model, xgb_pred),
        'y_test': y_test
    }

# Visualize results
def visualize_results(results, X):
    # Define forest cover type names (adjusted for 0-based indexing)
    cover_types = {
        0: 'Spruce/Fir',
        1: 'Lodgepole Pine',
        2: 'Ponderosa Pine',
        3: 'Cottonwood/Willow',
        4: 'Aspen',
        5: 'Douglas-fir',
        6: 'Krummholz'
    }
    
    y_test = results['y_test']
    
    # Plot confusion matrices
    for model_name in ['rf', 'xgb']:
        if model_name in results:
            model, pred = results[model_name]
            plt.figure(figsize=(12, 8))
            cm = confusion_matrix(y_test, pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix - {model_name.upper()}')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.savefig(f'confusion_matrix_{model_name}.png')
            plt.close()
            
            # Print classification report
            print(f"\nClassification Report - {model_name.upper()}:")
            print(classification_report(y_test, pred, 
                  target_names=[cover_types[i] for i in range(7)]))
            
            # Feature importance plot
            if model_name == 'rf':
                plt.figure(figsize=(15, 8))
                importances = pd.DataFrame({
                    'feature': X.columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                sns.barplot(data=importances.head(20), x='importance', y='feature')
                plt.title('Top 20 Most Important Features (Random Forest)')
                plt.xlabel('Feature Importance')
                plt.tight_layout()
                plt.savefig('feature_importance.png')
                plt.close()

def main():
    # Load and process data
    data_path = 'covertype/covtype.data.gz'
    df = load_data(data_path)
    X, y = preprocess_data(df)
    
    # Train and evaluate models
    results = train_and_evaluate(X, y)
    
    # Visualize results
    visualize_results(results, X)

if __name__ == "__main__":
    main() 