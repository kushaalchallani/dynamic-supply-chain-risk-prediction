#!/usr/bin/env python3
"""
Demo script to show real-time supply chain risk predictions
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

def load_bin(file_path):
    """Load binary file"""
    with open(file_path, 'rb') as f:
        return pickle.load(f)

def demo_predictions():
    """Demonstrate model predictions on sample data"""
    print("=" * 80)
    print("🚛 SUPPLY CHAIN RISK PREDICTION SYSTEM - DEMO")
    print("=" * 80)
    
    # Load the trained model and preprocessor
    print("📦 Loading trained model...")
    model = load_bin('artifacts/model_trainer/trained_model.pkl')
    preprocessor = load_bin('artifacts/data_transformation/preprocessor.pkl')
    
    # Create sample supplier scenarios
    sample_suppliers = pd.DataFrame({
        'supplier_id': [1001, 1002, 1003, 1004],
        'supplier_name': [
            'TechComponents Ltd',
            'GlobalManufacturing Corp',
            'RiskySupliers Inc',
            'ReliableGoods Co'
        ],
        'country': ['Germany', 'China', 'Brazil', 'Japan'],
        'supplier_tier': ['Tier 1', 'Tier 2', 'Tier 3', 'Tier 1'],
        'financial_health_score': [85, 72, 45, 92],
        'delivery_performance': [95, 88, 65, 98],
        'quality_score': [92, 85, 60, 95],
        'price_volatility': [5, 15, 35, 8],
        'geopolitical_risk': [2, 6, 8, 1],
        'weather_impact_score': [3, 7, 9, 2],
        'lead_time_days': [14, 25, 45, 12],
        'inventory_turnover': [12, 8, 4, 15]
    })
    
    print(f"📊 Analyzing {len(sample_suppliers)} suppliers...")
    print()
    
    # Prepare features for prediction
    feature_cols = [
        'financial_health_score', 'delivery_performance', 'quality_score',
        'price_volatility', 'geopolitical_risk', 'weather_impact_score',
        'lead_time_days', 'inventory_turnover', 'country', 'supplier_tier'
    ]
    
    X = sample_suppliers[feature_cols]
    X_transformed = preprocessor.transform(X)
    
    # Make predictions
    predictions = model.predict(X_transformed)
    
    # Add predictions to dataframe
    sample_suppliers['predicted_risk_score'] = predictions
    sample_suppliers['risk_category'] = sample_suppliers['predicted_risk_score'].apply(
        lambda x: 'HIGH' if x >= 70 else 'MEDIUM' if x >= 40 else 'LOW'
    )
    
    # Display results
    for idx, supplier in sample_suppliers.iterrows():
        risk_emoji = "🔴" if supplier['risk_category'] == 'HIGH' else "🟡" if supplier['risk_category'] == 'MEDIUM' else "🟢"
        
        print(f"{risk_emoji} {supplier['supplier_name']} ({supplier['country']})")
        print(f"   Risk Score: {supplier['predicted_risk_score']:.1f}/100")
        print(f"   Risk Level: {supplier['risk_category']}")
        print(f"   Financial Health: {supplier['financial_health_score']}")
        print(f"   Delivery Performance: {supplier['delivery_performance']}%")
        print(f"   Quality Score: {supplier['quality_score']}")
        print(f"   Lead Time: {supplier['lead_time_days']} days")
        print()
    
    # Summary statistics
    print("📈 RISK DISTRIBUTION SUMMARY:")
    risk_counts = sample_suppliers['risk_category'].value_counts()
    for category, count in risk_counts.items():
        percentage = (count / len(sample_suppliers)) * 100
        print(f"   {category}: {count} suppliers ({percentage:.1f}%)")
    
    print(f"\n📊 Average Risk Score: {sample_suppliers['predicted_risk_score'].mean():.1f}")
    print(f"📊 Risk Score Range: {sample_suppliers['predicted_risk_score'].min():.1f} - {sample_suppliers['predicted_risk_score'].max():.1f}")
    
    print("\n" + "=" * 80)
    print("✅ Demo completed! The model is ready for hackathon presentation.")
    print("=" * 80)

if __name__ == "__main__":
    demo_predictions()