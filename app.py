import os
import datetime
import pandas as pd
import numpy as np
import joblib
from flask import Flask, render_template, request, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = 'rising_waters_secret_key_for_flash_messages'

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
HISTORY_PATH = os.path.join(BASE_DIR, "dataset", "prediction_history.csv")

# Global model and preprocessor objects
model = None
scaler = None
imputer = None
model_name = "Best Trained Model"

def load_ml_components():
    global model, scaler, imputer, model_name
    model_path = os.path.join(MODELS_DIR, 'best_model.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    imputer_path = os.path.join(MODELS_DIR, 'imputer.pkl')
    
    if os.path.exists(model_path) and os.path.exists(scaler_path) and os.path.exists(imputer_path):
        try:
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            imputer = joblib.load(imputer_path)
            # Find the actual model class name
            model_name = type(model).__name__
            print(f"ML components loaded successfully! Best Model: {model_name}")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    else:
        print("ML model files not found. Please train models first using model_training.py")
        return False

# Load models at startup if they exist
load_ml_components()

# Feature names in the exact training order
FEATURE_COLS = [
    'Annual_Rainfall',
    'Seasonal_Rainfall',
    'River_Level',
    'Elevation',
    'Humidity',
    'Cloud_Visibility',
    'Water_Accumulation'
]

def save_to_history(inputs, flood_risk, confidence):
    """Appends a prediction record to the CSV history file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record = {
        'Timestamp': timestamp,
        'Annual_Rainfall': inputs[0],
        'Seasonal_Rainfall': inputs[1],
        'River_Level': inputs[2],
        'Elevation': inputs[3],
        'Humidity': inputs[4],
        'Cloud_Visibility': inputs[5],
        'Water_Accumulation': inputs[6],
        'Flood_Risk': flood_risk,
        'Confidence': f"{confidence:.1f}%"
    }
    
    df_new = pd.DataFrame([record])
    
    if os.path.exists(HISTORY_PATH):
        try:
            df_new.to_csv(HISTORY_PATH, mode='a', header=False, index=False)
        except Exception as e:
            print(f"Error writing prediction history: {e}")
    else:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        try:
            df_new.to_csv(HISTORY_PATH, index=False)
        except Exception as e:
            print(f"Error writing prediction history: {e}")

def get_history(limit=5):
    """Reads the last N prediction records from history."""
    if os.path.exists(HISTORY_PATH):
        try:
            df = pd.read_csv(HISTORY_PATH)
            # Return records in reverse chronological order
            return df.tail(limit).iloc[::-1].to_dict('records')
        except Exception as e:
            print(f"Error reading prediction history: {e}")
            return []
    return []

@app.route('/')
def index():
    # Load models if not loaded yet
    if model is None:
        load_ml_components()
        
    model_loaded = (model is not None)
    return render_template('index.html', model_loaded=model_loaded, model_name=model_name)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['GET'])
def predict_form():
    if model is None:
        if not load_ml_components():
            return render_template('predict.html', error="Prediction system is offline. Machine Learning models have not been trained yet. Please contact system administrator.")
            
    return render_template('predict.html')

@app.route('/result', methods=['GET', 'POST'])
def result():
    if request.method == 'GET':
        return redirect('/predict')
        
    # POST request - Process prediction
    if model is None:
        if not load_ml_components():
            return render_template('predict.html', error="Model files missing. Run model training first.")

    try:
        # Extract and validate form inputs
        raw_annual = request.form.get('annual_rainfall')
        raw_seasonal = request.form.get('seasonal_rainfall')
        raw_river = request.form.get('river_level')
        raw_elevation = request.form.get('elevation')
        raw_humidity = request.form.get('humidity')
        raw_visibility = request.form.get('cloud_visibility')
        raw_accumulation = request.form.get('water_accumulation')
        
        # Verify no empty inputs
        if not all([raw_annual, raw_seasonal, raw_river, raw_elevation, raw_humidity, raw_visibility, raw_accumulation]):
            raise ValueError("All parameters are required. Please fill in all fields.")
            
        annual_rainfall = float(raw_annual)
        seasonal_rainfall = float(raw_seasonal)
        river_level = float(raw_river)
        elevation = float(raw_elevation)
        humidity = float(raw_humidity)
        cloud_visibility = float(raw_visibility)
        water_accumulation = float(raw_accumulation)
        
        # Ranges checks for validation
        if not (800 <= annual_rainfall <= 4500):
            raise ValueError("Annual Rainfall must be between 800 and 4500 mm.")
        if not (200 <= seasonal_rainfall <= 2500):
            raise ValueError("Seasonal Rainfall must be between 200 and 2500 mm.")
        if not (0 <= river_level <= 15):
            raise ValueError("River Level must be between 0 and 15 meters.")
        if not (0 <= elevation <= 1000):
            raise ValueError("Elevation must be between 0 and 1000 meters.")
        if not (0 <= humidity <= 100):
            raise ValueError("Humidity must be between 0 and 100 percent.")
        if not (1 <= cloud_visibility <= 10):
            raise ValueError("Cloud Visibility Index must be between 1 and 10.")
        if not (1 <= water_accumulation <= 10):
            raise ValueError("Water Accumulation Index must be between 1 and 10.")
            
        # Collect raw features
        input_features = [
            annual_rainfall,
            seasonal_rainfall,
            river_level,
            elevation,
            humidity,
            cloud_visibility,
            water_accumulation
        ]
        
        # Preprocess features: impute and scale
        features_arr = np.array(input_features).reshape(1, -1)
        features_imputed = imputer.transform(features_arr)
        features_scaled = scaler.transform(features_imputed)
        
        # Make Prediction
        prediction_class = int(model.predict(features_scaled)[0])
        
        # Get Confidence
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features_scaled)[0]
            confidence = float(probs[prediction_class] * 100)
        else:
            # Fallback for models without predict_proba
            confidence = 100.0
            
        # Assign risk labels
        if prediction_class == 1:
            flood_risk = "High Risk"
            # High risk might have confidence, but if model predicts high risk with 55% prob, let's show that.
        else:
            flood_risk = "Low Risk"
            
        # Save to csv history
        save_to_history(input_features, flood_risk, confidence)
        
        # Retrieve recent history for table display
        recent_history = get_history(limit=5)
        
        # Pass inputs as dictionary for display on result page
        inputs_dict = {
            'annual_rainfall': annual_rainfall,
            'seasonal_rainfall': seasonal_rainfall,
            'river_level': river_level,
            'elevation': elevation,
            'humidity': humidity,
            'cloud_visibility': cloud_visibility,
            'water_accumulation': water_accumulation
        }
        
        return render_template(
            'result.html',
            risk=flood_risk,
            confidence=round(confidence, 1),
            inputs=inputs_dict,
            history=recent_history,
            model_name=model_name
        )
        
    except ValueError as val_err:
        return render_template('predict.html', error=str(val_err))
    except Exception as e:
        return render_template('predict.html', error=f"An unexpected error occurred during prediction: {str(e)}")

# Custom filter for url_for wait, wait, the import has a typo: "url_score" instead of "url_for"
# Let me fix that. The import should be "from flask import Flask, render_template, request, redirect, url_for, flash"
# Let's write with "url_for".

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
