import sys
import os
from pathlib import Path

# Add the src directory to the path
project_root = Path(__file__).parent
sys.path.append(str(project_root / "src"))

from src.supply_chain_risk_prediction.pipelines.prediction_pipeline import CustomDataPredictor

def test_terminal_prediction():
    # Sample data matching the terminal output
    sample = {
        'supplier_id': 'SUP_001',
        'supplier_name': 'Global Manufacturing Co',
        'country': 'China',
        'supplier_tier': 'Tier_1',
        'financial_health_score': 65.0,
        'delivery_performance': 78.0,
        'quality_score': 82.0,
        'price_volatility': 4.2,
        'geopolitical_risk': 7.5,
        'weather_impact_score': 6.1,
        'lead_time_days': 45.0,
        'inventory_turnover': 5.2
    }
    
    print("Testing terminal prediction...")
    print(f"Sample: {sample['supplier_name']} ({sample['supplier_id']})")
    print("-" * 50)
    
    predictor = CustomDataPredictor()
    result = predictor.predict_from_dict(sample)
    
    print(f"Risk Score: {result['risk_score']:.2f}/100")
    print(f"Risk Category: {result['risk_category']}")
    if result.get('key_risk_factors'):
        print(f"Key Risk Factors: {', '.join(result['key_risk_factors'])}")
    if result.get('recommendations'):
        print(f"Recommendations: {result['recommendations'][0]}")
    
    return result

if __name__ == "__main__":
    test_terminal_prediction()