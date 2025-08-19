# Forest Cover Type Classification

This project implements a machine learning solution to predict forest cover types based on cartographic variables. The dataset contains observations of 30x30 meter cells from four wilderness areas in the Roosevelt National Forest of northern Colorado.

## Dataset Description

The dataset includes 581,012 instances with 54 features:
- 10 quantitative variables (elevation, aspect, slope, etc.)
- 4 binary wilderness area designations
- 40 binary soil type variables
- Target variable: 7 forest cover types

Forest Cover Types:
1. Spruce/Fir
2. Lodgepole Pine
3. Ponderosa Pine
4. Cottonwood/Willow
5. Aspen
6. Douglas-fir
7. Krummholz

## Project Structure

```
.
├── README.md
├── requirements.txt
├── forest_cover_classification.py
└── covertype/
    ├── covtype.data.gz
    ├── covtype.info
    └── old_covtype.info
```

## Setup and Installation

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Project

To run the classification:
```bash
python forest_cover_classification.py
```

This will:
1. Load and preprocess the data
2. Train Random Forest and XGBoost models
3. Generate evaluation metrics and visualizations:
   - Confusion matrices (saved as PNG files)
   - Classification reports
   - Feature importance plot (for Random Forest)

## Output Files

The script generates several visualization files:
- `confusion_matrix_rf.png`: Confusion matrix for Random Forest model
- `confusion_matrix_xgb.png`: Confusion matrix for XGBoost model
- `feature_importance.png`: Top 20 most important features from Random Forest

## Model Features

The project implements two models:
1. Random Forest Classifier
2. XGBoost Classifier

Both models are trained on standardized features and evaluated using:
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)
- Feature Importance Analysis (Random Forest only)

## Data Preprocessing

The preprocessing pipeline includes:
- Loading the gzipped CSV data
- Standardizing quantitative features
- Handling binary categorical variables (wilderness areas and soil types)
- Train-test splitting (80-20) 

## Results and Analysis

### Model Performance

#### Random Forest Classifier
- **Overall Accuracy**: 96%
- **Class-wise Performance**:
  - Spruce/Fir: 95% F1-score (94% recall, 97% precision)
  - Lodgepole Pine: 96% F1-score (97% recall, 95% precision)
  - Ponderosa Pine: 95% F1-score (96% recall, 94% precision)
  - Cottonwood/Willow: 88% F1-score (85% recall, 91% precision)
  - Aspen: 85% F1-score (77% recall, 94% precision)
  - Douglas-fir: 92% F1-score (90% recall, 93% precision)
  - Krummholz: 97% F1-score (96% recall, 97% precision)

#### XGBoost Classifier
- **Overall Accuracy**: 87%
- **Class-wise Performance**:
  - Spruce/Fir: 85% F1-score (84% recall, 86% precision)
  - Lodgepole Pine: 88% F1-score (90% recall, 87% precision)
  - Ponderosa Pine: 91% F1-score (91% recall, 90% precision)
  - Cottonwood/Willow: 89% F1-score (86% recall, 91% precision)
  - Aspen: 71% F1-score (59% recall, 89% precision)
  - Douglas-fir: 83% F1-score (82% recall, 85% precision)
  - Krummholz: 93% F1-score (92% recall, 94% precision)

### Key Findings

1. **Model Comparison**:
   - Random Forest consistently outperforms XGBoost across all forest cover types
   - Both models show robust performance with high precision and recall values
   - Random Forest achieves better balance between precision and recall

2. **Class-specific Performance**:
   - Best predicted classes:
     - Krummholz (97% F1 with RF, 93% with XGB)
     - Lodgepole Pine (96% F1 with RF, 88% with XGB)
   - Most challenging classes:
     - Aspen (85% F1 with RF, 71% with XGB)
     - Cottonwood/Willow (88% F1 with RF, 89% with XGB)

3. **Class Imbalance Impact**:
   - Lower performance on minority classes (Aspen and Cottonwood/Willow)
   - Strong performance on majority classes despite class imbalance
   - Models maintain good precision even for minority classes

### Visualization Outputs

The project generates three visualization files:

1. **Confusion Matrix (Random Forest)** - `confusion_matrix_rf.png`:
   - Shows the distribution of predicted vs actual forest cover types
   - Highlights where the model makes correct and incorrect predictions
   - Darker diagonal indicates strong classification performance

2. **Confusion Matrix (XGBoost)** - `confusion_matrix_xgb.png`:
   - Similar to Random Forest confusion matrix but with slightly more off-diagonal elements
   - Shows areas where XGBoost makes different predictions than Random Forest

3. **Feature Importance Plot** - `feature_importance.png`:
   - Displays the top 20 most influential features in prediction
   - Helps understand which environmental and cartographic variables are most crucial for forest cover type prediction

### Practical Applications

The high accuracy of these models, particularly the Random Forest classifier, makes them suitable for:
- Forest management and conservation planning
- Environmental impact assessments
- Ecological research and monitoring
- Land-use planning and resource management

### Recommendations for Improvement

1. **Data Collection**:
   - Gather more samples for minority classes (Aspen and Cottonwood/Willow)
   - Include additional environmental variables if available

2. **Model Optimization**:
   - Experiment with class weights to improve minority class prediction
   - Try ensemble methods combining Random Forest and XGBoost
   - Fine-tune hyperparameters for better performance

3. **Feature Engineering**:
   - Create interaction features between correlated variables
   - Develop domain-specific composite features 