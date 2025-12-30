# British Airways Customer Booking Prediction

## Project Overview

This project predicts whether a customer will **complete a flight booking** using machine learning. The analysis builds classification models trained on customer demographics, booking features, and travel history to identify high-intent customers and optimize marketing spend.

**Goal:** Build a predictive model to classify customers as likely/unlikely to complete their booking, enabling targeted marketing campaigns and improved conversion rates.

---

## Dataset Description

**File:** `data/customer_booking.csv`  
**Encoding:** ISO-8859-1

The dataset contains customer booking information including:
- **Customer features:** Demographics, past booking history
- **Booking details:** Flight route, booking channel, origin, trip type
- **Travel specifics:** Flight day, lead time
- **Target variable:** `booking_complete` (binary: 1 = completed, 0 = abandoned)

### Key Observations:
- **Class Imbalance:** The target variable is imbalanced—most customers do not complete bookings (real-world scenario where booking a holiday is relatively rare)
- **Categorical Features:** `sales_channel`, `booking_origin`, `trip_type`, `route` (high-cardinality)
- **Encoded Feature:** `flight_day` converted to ordinal (Mon=0 → Sun=6)

---

## Exploratory Data Analysis (EDA)

### Main Findings:

1. **Class Distribution:**
   - Significant imbalance between completed (minority) and abandoned (majority) bookings
   - This imbalance requires special handling in model training to avoid bias toward the majority class

2. **Categorical Features:**
   - `route`: High cardinality—many unique flight destinations
   - `sales_channel`, `booking_origin`, `trip_type`: Moderate to low cardinality
   - Encoded using `OrdinalEncoder` with `unknown_value=-1` to handle unseen categories at inference

3. **Feature Engineering:**
   - `flight_day` mapped to ordinal integers (0–6) to preserve natural ordering
   - All categorical features dynamically selected and transformed in preprocessing pipeline

---

## Data Preprocessing & Feature Engineering

### Pipeline Components:

1. **Feature Separation:**
   - **X (features):** All columns except `booking_complete`
   - **y (target):** `booking_complete` binary variable

2. **Train-Test Split:**
   - **80% training, 20% testing** with stratification (`stratify=y`)
   - Preserves class ratio in both sets (essential for imbalanced data)
   - **Random seed:** 42 for reproducibility

3. **Categorical Encoding:**
   - Used `ColumnTransformer` with `OrdinalEncoder`
   - Handles unknown categories gracefully (`unknown_value=-1`)

4. **Class Imbalance Handling:**
   - **Random Oversampling:** Duplicate minority class samples to balance training data
     - Applied to training set before hyperparameter tuning
     - Preserves all majority-class information while correcting class imbalance
   - **Random Undersampling:** Remove majority class samples (evaluated for comparison)

---

## Model Development & Training

### Models Evaluated:

1. **Random Forest Classifier**
   - Baseline model trained on both oversampled and undersampled data
   - Hyperparameter tuning via `GridSearchCV`

2. **Gradient Boosting Classifier**
   - Advanced ensemble method for comparison
   - Tuned alongside Random Forest

### Hyperparameter Tuning Strategy:

**Tool:** `GridSearchCV` with 5-fold cross-validation  
**Scoring Metric:** Recall (prioritizes finding completed bookings—minority class)  
**Tuning Data:** Oversampled training set (preserves majority-class information)

#### Random Forest Best Parameters:
```json
{
  "n_estimators": [20, 45, 70, 95],
  "max_depth": [10, 20, 30, 40]
}
```

#### Gradient Boosting Best Parameters:
```json
{
  "max_depth": [3, 4, 5, 6],
  "n_estimators": [50, 75, 100, 125]
}
```

**Why Oversample for Tuning?**
- Balances classes while keeping all majority examples
- Hyperparameter search sees representative patterns for both classes
- Results in better generalization to the original, untouched data distribution
- Always evaluate on original test set for true real-world performance

---

## Model Evaluation & Results

### Metrics Comparison (Test Set):

| Metric | Random Forest | Gradient Boosting |
|--------|---------------|------------------|
| **Accuracy** | [See notebook] | [See notebook] |
| **Precision (Class 1)** | [See notebook] | [See notebook] |
| **Recall (Class 1)** | [See notebook] | [See notebook] |
| **F1-Score (Class 1)** | [See notebook] | [See notebook] |
| **ROC-AUC** | [See notebook] | [See notebook] |

### Key Performance Indicators:

- **Recall:** Proportion of actual bookings correctly identified (minimizes missed opportunities)
- **Precision:** Proportion of predicted bookings that are correct (quality of targeting)
- **ROC-AUC:** Overall discrimination ability across all classification thresholds (0.5 = random, 1.0 = perfect)

---

## Feature Importance Analysis

### Top Features (Random Forest):
The model identified key drivers of booking completion. See feature importance visualization in notebook for detailed rankings.

### Top Features (Gradient Boosting):
Gradient Boosting provides an alternative perspective on feature importance, often highlighting different patterns than Random Forest.

**Business Insights:**
- Identify which customer attributes most strongly predict booking completion
- Use insights to refine marketing targeting and customer segmentation
- Prioritize data collection for high-importance features

---

## Model Deployment

### Saved Artifacts:

1. **`models/random_forest_tuned.pkl`**
   - Production-ready Random Forest model (serialized with `joblib`)
   - Includes preprocessing pipeline (ordinal encoding) for end-to-end inference

2. **`models/gradient_boosting_tuned.pkl`**
   - Production-ready Gradient Boosting model
   - Includes preprocessing pipeline

3. **`models/hyperparameters.json`**
   - Best tuned hyperparameters for both models
   - Cross-validation configuration (5 folds, recall scoring)
   - Reference for reproducibility and future tuning

### Production Inference Example:
```python
import joblib

# Load model
model = joblib.load('models/random_forest_tuned.pkl')

# Predict on new data
predictions = model.predict(X_new)  # Class labels (0 or 1)
probabilities = model.predict_proba(X_new)[:, 1]  # Booking completion probability
```

---

## Next Steps & Recommendations

### 1. **Model Selection & Deployment:**
   - Choose between Random Forest and Gradient Boosting based on business requirements
   - Deploy best model as batch pipeline or real-time API endpoint

### 2. **A/B Testing:**
   - Run controlled campaign using model predictions
   - Compare conversion rates between model-targeted and control groups
   - Validate real-world performance

### 3. **Monitoring & Retraining:**
   - Monitor model performance over time (data drift, concept drift)
   - Establish retraining schedule (e.g., monthly, quarterly)
   - Track feature distributions and target shift

### 4. **Model Improvements:**
   - Experiment with additional features (e.g., user behavior sequences, temporal patterns)
   - Evaluate ensemble methods combining RF and GB predictions
   - Consider advanced techniques (neural networks, SHAP explanations)

### 5. **Business Application:**
   - Integrate predictions into marketing automation platform
   - Create customer segments based on booking probability
   - Design targeted retention campaigns for high-intent abandoners

---

## Files & Folder Structure

```
.
├── British_Airways_Customer_Booking_Prediction.ipynb   # Main analysis notebook
├── data/
│   └── customer_booking.csv                              # Raw data
├── models/
│   ├── random_forest_tuned.pkl                          # Tuned RF model
│   ├── gradient_boosting_tuned.pkl                      # Tuned GB model
│   └── hyperparameters.json                             # Best hyperparameters
├── README.md                                             # This file
├── requirements.txt                                      # Python dependencies
└── generate_presentation.py                              # PowerPoint generator script
```

---

## How to Reproduce Results

### Environment Setup:
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Run the Analysis:
Open `British_Airways_Customer_Booking_Prediction.ipynb` in Jupyter and execute cells top-to-bottom (all random seeds are set to 42 for reproducibility).

### Generate PowerPoint Presentation:
```bash
python generate_presentation.py
```
Outputs: `customer_booking_presentation.pptx`

---

## Dependencies

- **Data Processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine Learning:** scikit-learn, imbalanced-learn
- **Model Persistence:** joblib
- **Presentation:** python-pptx

See `requirements.txt` for versions.

---

## Key Takeaways

1. **Class Imbalance is Critical:** Oversampling was essential to prevent the model from ignoring minority bookings
2. **Recall-Focused Tuning:** Optimizing for recall (finding bookings) aligns with business goal of identifying conversion opportunities
3. **Ensemble Methods Excel:** Both Random Forest and Gradient Boosting provided strong performance; hyperparameter tuning improved generalization
4. **Feature Importance Drives Strategy:** Understanding which features matter most informs marketing priorities
5. **Test Set Evaluation:** Final metrics on untouched test set reflect true real-world performance

---

## Contact & Questions

For questions about the analysis, refer to the notebook cells or review the detailed comments in `British_Airways_Customer_Booking_Prediction.ipynb`.

---

**Last Updated:** December 30, 2025  
**Status:** Production-Ready Models Saved
