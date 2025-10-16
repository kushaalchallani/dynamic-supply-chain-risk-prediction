import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def create_basic_model():
    """Create a basic trained model for the Flask app"""
    
    print("🚀 Creating basic trained model for Flask app...")
    
    # Create artifacts directories
    artifacts_dir = Path("artifacts")
    model_dir = artifacts_dir / "model_trainer"
    transform_dir = artifacts_dir / "data_transformation"
    
    for dir_path in [artifacts_dir, model_dir, transform_dir]:
        dir_path.mkdir(exist_ok=True)
        
    # Check if we have the sample dataset
    data_file = Path("real_supply_chain_data.csv")
    if not data_file.exists():
        print("❌ Sample dataset not found. Creating basic synthetic data...")
        # Create basic synthetic data
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'country': np.random.choice(['USA', 'China', 'Germany', 'India', 'Japan'], n_samples),
            'supplier_tier': np.random.choice(['Tier_1', 'Tier_2', 'Tier_3'], n_samples),
            'financial_health_score': np.random.uniform(60, 100, n_samples),
            'delivery_performance': np.random.uniform(75, 100, n_samples),
            'quality_score': np.random.uniform(70, 100, n_samples),
            'price_volatility': np.random.uniform(0, 20, n_samples),
            'geopolitical_risk': np.random.uniform(0, 30, n_samples),
            'weather_impact_score': np.random.uniform(0, 25, n_samples),
            'lead_time_days': np.random.uniform(5, 60, n_samples),
            'inventory_turnover': np.random.uniform(2, 15, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Create target variable
        df['risk_score'] = (
            (100 - df['delivery_performance']) * 0.3 +
            (100 - df['quality_score']) * 0.2 +
            (100 - df['financial_health_score']) * 0.2 +
            df['geopolitical_risk'] * 0.1 +
            df['weather_impact_score'] * 0.1 +
            df['price_volatility'] * 0.1
        )
        df['risk_score'] = np.clip(df['risk_score'], 0, 100)
        
    else:
        print("📊 Loading existing sample dataset...")
        df = pd.read_csv(data_file)
    
    print(f"📈 Dataset shape: {df.shape}")
    
    # Prepare features
    feature_columns = [
        'financial_health_score', 'delivery_performance', 'quality_score', 
        'price_volatility', 'geopolitical_risk', 'weather_impact_score',
        'lead_time_days', 'inventory_turnover'
    ]
    
    # Ensure columns exist
    for col in feature_columns:
        if col not in df.columns:
            if col == 'financial_health_score':
                df[col] = np.random.uniform(60, 100, len(df))
            elif col == 'delivery_performance':
                df[col] = np.random.uniform(75, 100, len(df))
            elif col == 'quality_score':
                df[col] = np.random.uniform(70, 100, len(df))
            elif col == 'weather_impact_score':
                df[col] = np.random.uniform(0, 25, len(df))
            elif col == 'lead_time_days':
                df[col] = np.random.uniform(5, 60, len(df))
            elif col == 'inventory_turnover':
                df[col] = np.random.uniform(2, 15, len(df))
            else:
                df[col] = np.random.uniform(0, 100, len(df))
    
    if 'country' not in df.columns:
        df['country'] = np.random.choice(['USA', 'China', 'Germany'], len(df))
    if 'supplier_tier' not in df.columns:
        df['supplier_tier'] = np.random.choice(['Tier 1', 'Tier 2', 'Tier 3'], len(df))
    
    # Encode categorical variables
    country_encoder = LabelEncoder()
    tier_encoder = LabelEncoder()
    
    df['country_encoded'] = country_encoder.fit_transform(df['country'].astype(str))
    df['tier_encoded'] = tier_encoder.fit_transform(df['supplier_tier'].astype(str))
    
    # Prepare features
    X = df[feature_columns + ['country_encoded', 'tier_encoded']]
    y = df['risk_score']
    
    # Train model
    print("🔧 Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    print(f"✅ Model R² Score: {r2:.3f}")
    
    # Save everything
    print("💾 Saving model...")
    joblib.dump(model, model_dir / "trained_model.pkl")
    joblib.dump(scaler, transform_dir / "preprocessor.pkl")
    joblib.dump(country_encoder, transform_dir / "country_encoder.pkl")
    joblib.dump(tier_encoder, transform_dir / "supplier_tier_encoder.pkl")
    joblib.dump(feature_columns + ['country_encoded', 'tier_encoded'], 
                transform_dir / "feature_columns.pkl")
    
    print("🎉 Training completed!")
    return True

if __name__ == "__main__":
    create_basic_model()