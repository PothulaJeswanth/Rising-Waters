import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# Set styles for beautiful visualizations matching disaster theme
sns.set_theme(style="darkgrid")
plt.rcParams.update({
    'figure.facecolor': '#0d1b2a',
    'axes.facecolor': '#1b263b',
    'text.color': '#e0e1dd',
    'axes.labelcolor': '#e0e1dd',
    'xtick.color': '#e0e1dd',
    'ytick.color': '#e0e1dd',
    'axes.edgecolor': '#415a77',
    'grid.color': '#415a77',
    'font.family': 'sans-serif'
})

def preprocess_and_train(dataset_path, models_dir, images_dir):
    print("--- Phase 1: Data Preprocessing ---")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please run generate_dataset.py first.")
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Check for missing values
    missing = df.isnull().sum()
    print("Missing values per column:\n", missing[missing > 0])
    
    # Split into features (X) and target (y)
    X = df.drop(columns=['Flood_Occurrence'])
    y = df['Flood_Occurrence']
    
    feature_names = X.columns.tolist()
    
    # Handle missing values using SimpleImputer (mean strategy)
    imputer = SimpleImputer(strategy='mean')
    X_imputed = imputer.fit_transform(X)
    
    # Scale features using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # Ensure folders exist
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    
    # Save preprocessing objects
    joblib.dump(imputer, os.path.join(models_dir, 'imputer.pkl'))
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    print("Saved imputer.pkl and scaler.pkl to models/")
    
    print("\n--- Phase 2: Exploratory Data Analysis (EDA) & Visualization ---")
    generate_eda_plots(df, X_imputed, feature_names, images_dir)
    
    print("\n--- Phase 3: Model Training & Evaluation ---")
    
    # Initialize classifiers
    models = {
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=7),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, eval_metric='logloss', random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
        print(f"[{name}] Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        
    # Compare models and select best-performing one
    print("\n--- Phase 4: Model Selection ---")
    best_model_name = max(results, key=lambda k: results[k]['accuracy'])
    best_model_info = results[best_model_name]
    
    print(f"Best model based on Accuracy: **{best_model_name}** ({best_model_info['accuracy']:.4f})")
    
    # Save the best model
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(best_model_info['model'], best_model_path)
    print(f"Saved {best_model_name} model to {best_model_path}")
    
    # Generate feature importance chart for the best model (or Random Forest / XGBoost / DT if they support it)
    best_model = best_model_info['model']
    plot_feature_importance(best_model, best_model_name, feature_names, images_dir)
    
    # Plot model comparison chart
    plot_model_comparison(results, images_dir)
    
    # Save training report as text or display
    print("\nSummary Comparison Table:")
    print(f"{'Model':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 65)
    for name, metrics in results.items():
        print(f"{name:<20} | {metrics['accuracy']:<10.4f} | {metrics['precision']:<10.4f} | {metrics['recall']:<10.4f} | {metrics['f1_score']:<10.4f}")
        
    return results, best_model_name

def generate_eda_plots(df, X_imputed_array, feature_names, images_dir):
    # Recreate clean dataframe with imputed values for EDA plotting
    df_clean = pd.DataFrame(X_imputed_array, columns=feature_names)
    df_clean['Flood_Occurrence'] = df['Flood_Occurrence'].values
    
    # Plot 1: Annual Rainfall vs Seasonal Rainfall distribution
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df_clean, x='Annual_Rainfall', hue='Flood_Occurrence', kde=True, ax=ax[0], palette=['#3a86c8', '#ff006e'], multiple="stack")
    ax[0].set_title('Annual Rainfall Distribution by Flood Event', fontsize=12, pad=10, color='#e0e1dd')
    ax[0].set_xlabel('Annual Rainfall (mm)')
    ax[0].set_ylabel('Count')
    
    sns.histplot(df_clean, x='Seasonal_Rainfall', hue='Flood_Occurrence', kde=True, ax=ax[1], palette=['#3a86c8', '#ff006e'], multiple="stack")
    ax[1].set_title('Seasonal Rainfall Distribution by Flood Event', fontsize=12, pad=10, color='#e0e1dd')
    ax[1].set_xlabel('Seasonal Rainfall (mm)')
    ax[1].set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'rainfall_distributions.png'), dpi=150, facecolor='#0d1b2a')
    plt.close()
    
    # Plot 2: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    corr = df_clean.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, center=0,
                square=True, linewidths=.5, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix of Meteorological Factors', fontsize=14, pad=15, color='#e0e1dd')
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'correlation_heatmap.png'), dpi=150, facecolor='#0d1b2a')
    plt.close()
    
    # Plot 3: Environmental Factors vs Flood Occurrence
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=df_clean, x='Flood_Occurrence', y='River_Level', ax=ax[0], palette=['#415a77', '#d90429'])
    ax[0].set_title('River Water Levels vs Flood Occurrence', fontsize=12, pad=10)
    ax[0].set_xticklabels(['Low Risk (No Flood)', 'High Risk (Flood)'])
    ax[0].set_xlabel('')
    ax[0].set_ylabel('River Level (meters)')
    
    sns.boxplot(data=df_clean, x='Flood_Occurrence', y='Cloud_Visibility', ax=ax[1], palette=['#415a77', '#d90429'])
    ax[1].set_title('Cloud Visibility Index vs Flood Occurrence', fontsize=12, pad=10)
    ax[1].set_xticklabels(['Low Risk (No Flood)', 'High Risk (Flood)'])
    ax[1].set_xlabel('')
    ax[1].set_ylabel('Cloud Visibility Index (1-10)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'environmental_factors.png'), dpi=150, facecolor='#0d1b2a')
    plt.close()
    print("EDA Plots saved to static/images/")

def plot_feature_importance(model, model_name, feature_names, images_dir):
    plt.figure(figsize=(10, 6))
    
    # Extract importances if model supports it
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # For linear models (if we had any), absolute coef
        importances = np.abs(model.coef_[0])
    else:
        # KNN doesn't have intrinsic feature importance, use Random Forest as representative if KNN is best
        rf_rep = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        # fit on dummy values to get representative importance
        # Wait, let's just train Random Forest feature importance since it represents physical model
        print("Using Random Forest to estimate feature importances since model does not support it directly.")
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(BASE_DIR, "dataset", "flood_data.csv")
        X_df = pd.read_csv(dataset_path).drop(columns=['Flood_Occurrence']).dropna()
        y_df = pd.read_csv(dataset_path).loc[X_df.index, 'Flood_Occurrence']
        rf_rep.fit(X_df, y_df)
        importances = rf_rep.feature_importances_
        model_name = f"Random Forest Estimator (representing {model_name})"
        
    indices = np.argsort(importances)[::-1]
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    # Disaster color scheme gradient
    colors = sns.color_palette("flare", len(sorted_importances))
    
    sns.barplot(x=sorted_importances, y=sorted_features, palette=colors)
    plt.title(f'Feature Importance Matrix - {model_name}', fontsize=14, pad=15, color='#e0e1dd')
    plt.xlabel('Relative Importance Value')
    plt.ylabel('Predictive Features')
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'feature_importance.png'), dpi=150, facecolor='#0d1b2a')
    plt.close()
    print("Feature importance chart saved to static/images/")

def plot_model_comparison(results, images_dir):
    models = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models]
    f1_scores = [results[m]['f1_score'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#3a86c8')
    rects2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', color='#00b4d8')
    
    ax.set_ylabel('Score')
    ax.set_title('Flood Prediction Model Evaluation Metrics', fontsize=14, pad=15, color='#e0e1dd')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(facecolor='#1b263b', labelcolor='#e0e1dd')
    ax.set_ylim(0, 1.1)
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', color='#e0e1dd', fontsize=9)
            
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig(os.path.join(images_dir, 'model_comparison.png'), dpi=150, facecolor='#0d1b2a')
    plt.close()
    print("Model comparison chart saved to static/images/")

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(BASE_DIR, "dataset", "flood_data.csv")
    models_dir = os.path.join(BASE_DIR, "models")
    images_dir = os.path.join(BASE_DIR, "static", "images")
    
    preprocess_and_train(dataset_path, models_dir, images_dir)
