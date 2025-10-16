#!/usr/bin/env python3#!/usr/bin/env python3

""""""

"""
Simple training script to create basic models for the Flask app
"""

""""""



import pandas as pdimport pandas as pd

import numpy as npimport numpy as np

from pathlib import Pathfrom pathlib import Path

import joblibimport joblib

from sklearn.ensemble import RandomForestRegressorfrom sklearn.ensemble import RandomForestRegressor

from sklearn.preprocessing import StandardScaler, LabelEncoderfrom sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.model_selection import train_test_splitfrom sklearn.model_selection import train_test_split

from sklearn.metrics import mean_squared_error, r2_scorefrom sklearn.metrics import mean_squared_error, r2_score

import osimport os



def create_basic_model():def create_basic_model():

    """Create a basic trained model for the Flask app"""    """Create a basic trained model for the Flask app"""

        

    print("🚀 Creating basic trained model for Flask app...")    print("🚀 Creating basic trained model for Flask app...")

        

    # Create artifacts directories    # Create artifacts directories

    artifacts_dir = Path("artifacts")    artifacts_dir = Path("artifacts")

    model_dir = artifacts_dir / "model_trainer"    model_dir = artifacts_dir / "model_trainer"

    transform_dir = artifacts_dir / "data_transformation"    transform_dir = artifacts_dir / "data_transformation"

        

    for dir_path in [artifacts_dir, model_dir, transform_dir]:    for dir_path in [artifacts_dir, model_dir, transform_dir]:

        dir_path.mkdir(exist_ok=True)        dir_path.mkdir(exist_ok=True)

                

    # Check if we have the sample dataset    # Check if we have the sample dataset

    data_file = Path("real_supply_chain_data.csv")    data_file = Path("real_supply_chain_data.csv")

    if not data_file.exists():    if not data_file.exists():

        print("❌ Sample dataset not found. Creating basic synthetic data...")        print("❌ Sample dataset not found. Creating basic synthetic data...")

        # Create basic synthetic data        # Create basic synthetic data

        np.random.seed(42)        np.random.seed(42)

        n_samples = 1000        n_samples = 1000

                

        data = {        data = {

            'supplier_id': range(1, n_samples + 1),            'supplier_id': range(1, n_samples + 1),

            'country': np.random.choice(['USA', 'China', 'Germany', 'India', 'Japan'], n_samples),            'country': np.random.choice(['USA', 'China', 'Germany', 'India', 'Japan'], n_samples),

            'supplier_tier': np.random.choice(['Tier 1', 'Tier 2', 'Tier 3'], n_samples),            'supplier_tier': np.random.choice(['Tier 1', 'Tier 2', 'Tier 3'], n_samples),

            'annual_volume': np.random.uniform(100000, 10000000, n_samples),            'annual_volume': np.random.uniform(100000, 10000000, n_samples),

            'delivery_performance': np.random.uniform(75, 100, n_samples),            'delivery_performance': np.random.uniform(75, 100, n_samples),

            'quality_score': np.random.uniform(70, 100, n_samples),            'quality_score': np.random.uniform(70, 100, n_samples),

            'financial_health': np.random.uniform(60, 100, n_samples),            'financial_health': np.random.uniform(60, 100, n_samples),

            'geopolitical_risk': np.random.uniform(0, 30, n_samples),            'geopolitical_risk': np.random.uniform(0, 30, n_samples),

            'weather_risk': np.random.uniform(0, 25, n_samples),            'weather_risk': np.random.uniform(0, 25, n_samples),

            'lead_time': np.random.uniform(5, 60, n_samples),            'lead_time': np.random.uniform(5, 60, n_samples),

            'price_volatility': np.random.uniform(0, 20, n_samples)            'price_volatility': np.random.uniform(0, 20, n_samples)

        }        }

                

        df = pd.DataFrame(data)        df = pd.DataFrame(data)

                

        # Create target variable (risk_score)        # Create target variable (risk_score)

        df['risk_score'] = (        df['risk_score'] = (

            (100 - df['delivery_performance']) * 0.3 +            (100 - df['delivery_performance']) * 0.3 +

            (100 - df['quality_score']) * 0.2 +            (100 - df['quality_score']) * 0.2 +

            (100 - df['financial_health']) * 0.2 +            (100 - df['financial_health']) * 0.2 +

            df['geopolitical_risk'] * 0.1 +            df['geopolitical_risk'] * 0.1 +

            df['weather_risk'] * 0.1 +            df['weather_risk'] * 0.1 +

            df['price_volatility'] * 0.1 +            df['price_volatility'] * 0.1 +

            np.random.normal(0, 2, n_samples)  # Add some noise            np.random.normal(0, 2, n_samples)  # Add some noise

        )        )

                

        # Ensure risk_score is within 0-100 range        # Ensure risk_score is within 0-100 range

        df['risk_score'] = np.clip(df['risk_score'], 0, 100)        df['risk_score'] = np.clip(df['risk_score'], 0, 100)

                

    else:    else:

        print("📊 Loading existing sample dataset...")        print("📊 Loading existing sample dataset...")

        df = pd.read_csv(data_file)        df = pd.read_csv(data_file)

        

    print(f"📈 Dataset shape: {df.shape}")    print(f"📈 Dataset shape: {df.shape}")

    print(f"🎯 Target column: risk_score (mean: {df['risk_score'].mean():.2f})")    print(f"🎯 Target column: risk_score (mean: {df['risk_score'].mean():.2f})")

        

    # Prepare features    # Prepare features

    feature_columns = [    feature_columns = [

        'annual_volume', 'delivery_performance', 'quality_score',         'annual_volume', 'delivery_performance', 'quality_score', 

        'financial_health', 'geopolitical_risk', 'weather_risk',        'financial_health', 'geopolitical_risk', 'weather_risk',

        'lead_time', 'price_volatility'        'lead_time', 'price_volatility'

    ]    ]

        

    # Ensure we have all required columns    # Ensure we have all required columns

    for col in feature_columns:    for col in feature_columns:

        if col not in df.columns:        if col not in df.columns:

            print(f"⚠️  Missing column {col}, creating with random values...")            print(f"⚠️  Missing column {col}, creating with random values...")

            df[col] = np.random.uniform(0, 100, len(df))            df[col] = np.random.uniform(0, 100, len(df))

        

    if 'country' not in df.columns:    if 'country' not in df.columns:

        df['country'] = np.random.choice(['USA', 'China', 'Germany'], len(df))        df['country'] = np.random.choice(['USA', 'China', 'Germany'], len(df))

    if 'supplier_tier' not in df.columns:    if 'supplier_tier' not in df.columns:

        df['supplier_tier'] = np.random.choice(['Tier 1', 'Tier 2', 'Tier 3'], len(df))        df['supplier_tier'] = np.random.choice(['Tier 1', 'Tier 2', 'Tier 3'], len(df))

        

    # Encode categorical variables    # Encode categorical variables

    country_encoder = LabelEncoder()    country_encoder = LabelEncoder()

    tier_encoder = LabelEncoder()    tier_encoder = LabelEncoder()

        

    df['country_encoded'] = country_encoder.fit_transform(df['country'].astype(str))    df['country_encoded'] = country_encoder.fit_transform(df['country'].astype(str))

    df['tier_encoded'] = tier_encoder.fit_transform(df['supplier_tier'].astype(str))    df['tier_encoded'] = tier_encoder.fit_transform(df['supplier_tier'].astype(str))

        

    # Prepare final feature set    # Prepare final feature set

    X = df[feature_columns + ['country_encoded', 'tier_encoded']]    X = df[feature_columns + ['country_encoded', 'tier_encoded']]

    y = df['risk_score']    y = df['risk_score']

        

    # Split data    # Split data

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        

    # Scale features    # Scale features

    scaler = StandardScaler()    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)    X_test_scaled = scaler.transform(X_test)

        

    # Train model    # Train model

    print("🔧 Training Random Forest model...")    print("🔧 Training Random Forest model...")

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

    model.fit(X_train_scaled, y_train)    model.fit(X_train_scaled, y_train)

        

    # Evaluate model    # Evaluate model

    y_pred = model.predict(X_test_scaled)    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)    mse = mean_squared_error(y_test, y_pred)

    r2 = r2_score(y_test, y_pred)    r2 = r2_score(y_test, y_pred)

        

    print(f"✅ Model Performance:")    print(f"✅ Model Performance:")

    print(f"   📊 R² Score: {r2:.3f}")    print(f"   📊 R² Score: {r2:.3f}")

    print(f"   📊 RMSE: {np.sqrt(mse):.3f}")    print(f"   📊 RMSE: {np.sqrt(mse):.3f}")

        

    # Save model and preprocessors    # Save model and preprocessors

    print("💾 Saving model and preprocessors...")    print("💾 Saving model and preprocessors...")

        

    # Save trained model    # Save trained model

    joblib.dump(model, model_dir / "trained_model.pkl")    joblib.dump(model, model_dir / "trained_model.pkl")

        

    # Save preprocessors    # Save preprocessors

    joblib.dump(scaler, transform_dir / "preprocessor.pkl")    joblib.dump(scaler, transform_dir / "preprocessor.pkl")

    joblib.dump(country_encoder, transform_dir / "country_encoder.pkl")    joblib.dump(country_encoder, transform_dir / "country_encoder.pkl")

    joblib.dump(tier_encoder, transform_dir / "supplier_tier_encoder.pkl")    joblib.dump(tier_encoder, transform_dir / "supplier_tier_encoder.pkl")

        

    # Save feature columns for reference    # Save feature columns for reference

    joblib.dump(feature_columns + ['country_encoded', 'tier_encoded'],     joblib.dump(feature_columns + ['country_encoded', 'tier_encoded'], 

                transform_dir / "feature_columns.pkl")                transform_dir / "feature_columns.pkl")

        

    print("🎉 Model training completed successfully!")    print("🎉 Model training completed successfully!")

    print(f"📁 Model saved to: {model_dir / 'trained_model.pkl'}")    print(f"📁 Model saved to: {model_dir / 'trained_model.pkl'}")

    print(f"📁 Preprocessors saved to: {transform_dir}")    print(f"📁 Preprocessors saved to: {transform_dir}")

        

    return True    return True



if __name__ == "__main__":if __name__ == "__main__":

    create_basic_model()    create_basic_model()