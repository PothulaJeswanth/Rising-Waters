# Rising Waters: Flood Prediction System

Rising Waters is an end-to-end, production-ready Machine Learning web application designed for early flood warnings and disaster risk management. The system evaluates real-time meteorological and terrain parameters to classify localized flood hazard potential (High Risk vs. Low Risk) along with predictive confidence levels.

## Key Features

1. **Hydrological Analysis Engine**: Real-time evaluation of:
   * Annual & Seasonal Precipitation (mm)
   * River Swelling Height (m)
   * Topographical Elevation (m)
   * Relative Humidity (%)
   * Cloud Visibility & Water Accumulation Indexes (1-10)
2. **Multi-Model Machine Learning Core**: Compares Decision Tree, Random Forest, K-Nearest Neighbors (KNN), and XGBoost Classifiers to deploy the highest-accuracy model dynamically.
3. **Interactive Dashboard & EDA Visualizations**: Direct interface illustrating feature correlations, distribution spreads, boxplot comparisons, and model evaluations.
4. **History Log Tracker**: Logs all predictions to a localized CSV ledger (`dataset/prediction_history.csv`) and displays recent alerts for tracking patterns.
5. **Robust Security & Validation**: Strict server-side bounds check and client-side form controls to prevent faulty forecasts.
6. **Disaster Management Theme**: A premium, responsive glassmorphism UI designed for tablets, desktops, and mobile configurations.

---

## Project Structure

```text
Rising-Waters-Flood-Prediction/
├── app.py                     # Flask web app backend and API routes
├── model_training.py          # Preprocessing, training pipeline, and EDA plotting
├── requirements.txt           # Python application dependencies
├── Procfile                   # Process configuration for web deployment
├── manifest.yml               # IBM Cloud Cloud Foundry configuration
├── README.md                  # Comprehensive system documentation
├── dataset/
│   ├── generate_dataset.py    # Generates a realistic synthetic meteorological dataset
│   ├── flood_data.csv         # Generated base training dataset
│   └── prediction_history.csv # Ledger logging user-input simulations
├── models/
│   ├── best_model.pkl         # Champion trained model (serialized)
│   ├── scaler.pkl             # Fitted StandardScaler
│   └── imputer.pkl            # Fitted SimpleImputer for handling NaNs
└── static/
    ├── css/
    │   └── style.css          # Disaster theme stylesheet
    ├── js/
    │   └── main.js            # Dual form controller & validation
    └── images/
        ├── rainfall_distributions.png  # Generated EDA Plot
        ├── correlation_heatmap.png     # Generated Correlation Heatmap
        ├── environmental_factors.png    # Swelling & Visibility Boxplots
        ├── model_comparison.png        # Evaluated ML Models Bar Chart
        └── feature_importance.png      # Key Predictors Weight Chart
```

---

## Technical Installation & Setup

### Prerequisites
* Python 3.9+ or `uv` package manager

### Local Execution Steps

1. **Clone or Extract Workspace**
   ```bash
   cd Rising-Waters-Flood-Prediction
   ```

2. **Set up Virtual Environment & Install Dependencies**
   Using standard Python:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```
   Or using `uv` (much faster):
   ```bash
   uv venv
   # On Windows: .\.venv\Scripts\activate
   uv pip install -r requirements.txt
   ```

3. **Generate Dataset**
   Compile the mock hydrological parameters (includes minor missing values to check imputation):
   ```bash
   python dataset/generate_dataset.py
   ```

4. **Train Machine Learning Pipeline**
   Executes model comparisons, writes best model serialization to `models/`, and generates EDA charts to `static/images/`:
   ```bash
   python model_training.py
   ```

5. **Start Flask Server**
   ```bash
   python app.py
   ```
   Open your browser and navigate to `http://localhost:5000` to interact with the system.

---

## Machine Learning Model Comparison

The training pipeline evaluates the following models using stratified cross-validation split:

| Model | Evaluation Formula / Description | Key Metric Goal |
| :--- | :--- | :--- |
| **Decision Tree** | Human-interpretable nested threshold splits | Base model |
| **Random Forest** | Bootstrap aggregating (bagging) of 100 deep estimators | Variance reduction |
| **K-Nearest Neighbors** | Matches input states against 7 nearest coordinate neighbors | Geometry based |
| **XGBoost Classifier** | Gradient boosting using regularized loss objectives | Ultimate accuracy |

The pipeline auto-selects the classifier matching the highest **Accuracy** score to load in `app.py`.

---

## IBM Cloud Deployment Guide

This repository contains pre-configured `Procfile` and `manifest.yml` for smooth deployment on IBM Cloud.

### Deploying using IBM Cloud CLI

1. **Log in to IBM Cloud CLI**
   ```bash
   ibmcloud login
   ```
2. **Target your Cloud Foundry org and space**
   ```bash
   ibmcloud target --cf
   ```
3. **Deploy the application**
   The CLI automatically reads `manifest.yml` and pushes the codebase using the Python buildpack:
   ```bash
   ibmcloud cf push
   ```
4. **Access Portal**: The output log will provide a URL (e.g. `https://rising-waters-flood-prediction-random-word.mybluemix.net`) containing your live warning portal.
