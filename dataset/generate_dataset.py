import os
import numpy as np
import pandas as pd

def generate_flood_dataset(output_path, num_samples=5000, seed=42):
    np.random.seed(seed)
    
    print(f"Generating synthetic flood dataset of {num_samples} samples...")
    
    # 1. Generate features
    # Annual Rainfall (mm)
    annual_rainfall = np.random.normal(loc=2200, scale=600, size=num_samples)
    annual_rainfall = np.clip(annual_rainfall, 800, 4500)
    
    # Seasonal Rainfall (mm) - typically correlated with annual rainfall
    seasonal_rainfall = annual_rainfall * np.random.uniform(0.3, 0.65, size=num_samples) + np.random.normal(loc=100, scale=50, size=num_samples)
    seasonal_rainfall = np.clip(seasonal_rainfall, 200, 2500)
    
    # River Level (meters, normal flow is 1-3m, flood warning levels > 6m)
    # Driven heavily by seasonal rainfall
    river_level = 1.0 + (seasonal_rainfall / 400.0) * np.random.uniform(1.0, 1.8, size=num_samples) + np.random.normal(loc=0.5, scale=0.3, size=num_samples)
    river_level = np.clip(river_level, 0.5, 12.0)
    
    # Elevation (meters above sea level) - independent landscape parameter
    elevation = np.random.exponential(scale=50, size=num_samples) + 2
    elevation = np.clip(elevation, 1, 350)
    
    # Humidity (%)
    humidity = 45 + (seasonal_rainfall / 2500.0) * 40 + np.random.normal(loc=5, scale=5, size=num_samples)
    humidity = np.clip(humidity, 30, 100)
    
    # Cloud Visibility (scale 1 to 10, where 10 is clear sky and 1 is extremely overcast/foggy)
    # Correlates negatively with seasonal rainfall
    cloud_visibility = 10.0 - (seasonal_rainfall / 2500.0) * 7.5 - np.random.uniform(0, 1.5, size=num_samples)
    cloud_visibility = np.clip(cloud_visibility, 1.0, 10.0)
    
    # Water Accumulation (scale 1 to 10) - driven by rainfall and drainage/elevation
    water_accumulation = (seasonal_rainfall / 2500.0) * 6.0 + (river_level / 12.0) * 3.0 - (elevation / 350.0) * 2.0 + np.random.normal(loc=1.5, scale=0.8, size=num_samples)
    water_accumulation = np.clip(water_accumulation, 1.0, 10.0)
    
    # 2. Determine target (Flood Occurrence) based on physical factors
    # Logistic regression equation to calculate probability
    # More rainfall, higher river level, more accumulation, lower elevation -> more flood risk
    z = (
        0.0012 * annual_rainfall + 
        0.0035 * seasonal_rainfall + 
        0.85 * river_level - 
        0.035 * elevation + 
        0.04 * humidity - 
        0.25 * cloud_visibility + 
        0.65 * water_accumulation - 
        8.2
    )
    
    probability = 1.0 / (1.0 + np.exp(-z))
    
    # Generate labels using the probability, adding some random noise (5% random flips)
    flood_occurrence = np.random.binomial(1, probability)
    
    # Introduce some noise flips
    noise_mask = np.random.rand(num_samples) < 0.03
    flood_occurrence[noise_mask] = 1 - flood_occurrence[noise_mask]
    
    # 3. Create DataFrame
    df = pd.DataFrame({
        'Annual_Rainfall': annual_rainfall,
        'Seasonal_Rainfall': seasonal_rainfall,
        'River_Level': river_level,
        'Elevation': elevation,
        'Humidity': humidity,
        'Cloud_Visibility': cloud_visibility,
        'Water_Accumulation': water_accumulation,
        'Flood_Occurrence': flood_occurrence
    })
    
    # Round float values for realistic datasets
    df['Annual_Rainfall'] = df['Annual_Rainfall'].round(1)
    df['Seasonal_Rainfall'] = df['Seasonal_Rainfall'].round(1)
    df['River_Level'] = df['River_Level'].round(2)
    df['Elevation'] = df['Elevation'].round(1)
    df['Humidity'] = df['Humidity'].round(1)
    df['Cloud_Visibility'] = df['Cloud_Visibility'].round(1)
    df['Water_Accumulation'] = df['Water_Accumulation'].round(1)
    
    # 4. Introduce minor missing values (NaNs) to test imputation in pipeline
    # Let's say ~1.5% of random values in Annual_Rainfall, River_Level, and Cloud_Visibility are missing
    for col in ['Annual_Rainfall', 'River_Level', 'Cloud_Visibility']:
        mask = np.random.rand(num_samples) < 0.015
        df.loc[mask, col] = np.nan
        
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Dataset generated and saved successfully to: {output_path}")
    print(df.info())
    print("\nTarget Class Distribution:")
    print(df['Flood_Occurrence'].value_counts(normalize=True))

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    generate_flood_dataset(os.path.join(BASE_DIR, "flood_data.csv"))

