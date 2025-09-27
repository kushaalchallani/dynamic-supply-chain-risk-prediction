"""
Simple script to create a realistic sample dataset
"""

import pandas as pd
import numpy as np
import logging

# Set up simple logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_real_dataset():
    """Create a realistic sample dataset"""
    
    np.random.seed(42)
    
    # Real industry patterns
    countries = ['China', 'USA', 'Germany', 'India', 'Japan', 'Brazil', 'Mexico', 'Vietnam', 'Thailand', 'Taiwan']
    tiers = ['Tier_1', 'Tier_2', 'Tier_3']
    industries = ['Electronics', 'Automotive', 'Textiles', 'Pharmaceuticals', 'Food', 'Chemicals']
    
    # Country risk profiles (based on real geopolitical assessments)
    country_risk = {
        'China': 0.4, 'India': 0.5, 'Brazil': 0.5, 'Mexico': 0.4, 'Vietnam': 0.45,
        'Thailand': 0.4, 'USA': 0.2, 'Germany': 0.15, 'Japan': 0.2, 'Taiwan': 0.25
    }
    
    data = []
    n_samples = 1500
    
    for i in range(n_samples):
        # Select characteristics
        country = np.random.choice(countries, p=[0.25, 0.15, 0.10, 0.15, 0.08, 0.08, 0.06, 0.05, 0.05, 0.03])
        tier = np.random.choice(tiers, p=[0.25, 0.45, 0.30])
        industry = np.random.choice(industries)
        
        # Get base risk
        base_risk = country_risk[country]
        tier_multiplier = {'Tier_1': 0.8, 'Tier_2': 1.0, 'Tier_3': 1.2}[tier]
        
        # Generate correlated features
        financial_health = max(20, min(100, 80 - base_risk * 30 - (tier_multiplier - 1) * 20 + np.random.normal(0, 8)))
        delivery_performance = max(50, min(100, 85 - base_risk * 20 - (tier_multiplier - 1) * 15 + np.random.normal(0, 6)))
        quality_score = max(40, min(100, 82 - base_risk * 18 - (tier_multiplier - 1) * 12 + np.random.normal(0, 5)))
        
        # Risk factors
        geopolitical_risk = base_risk * 10 + np.random.normal(0, 1.5)
        price_volatility = base_risk * 6 + np.random.exponential(1)
        weather_impact = base_risk * 7 + np.random.normal(0, 2)
        
        # Operational metrics
        lead_time = max(5, 30 + (tier_multiplier - 1) * 20 + base_risk * 15 + np.random.normal(0, 8))
        inventory_turnover = max(1, 8 - (tier_multiplier - 1) * 2 - base_risk * 2 + np.random.normal(0, 1))
        
        # Calculate risk score with realistic formula
        risk_score = (
            base_risk * 25 +  # Base country risk
            (100 - financial_health) * 0.25 +  # Financial risk
            (100 - delivery_performance) * 0.20 +  # Delivery risk
            (100 - quality_score) * 0.15 +  # Quality risk
            geopolitical_risk * 0.5 +  # Geopolitical
            price_volatility * 0.3 +  # Price volatility
            weather_impact * 0.2 +  # Weather
            np.random.normal(0, 3)  # Noise
        )
        risk_score = max(5, min(95, risk_score))
        
        # Generate realistic supplier name
        country_codes = {
            'China': 'CN', 'USA': 'US', 'Germany': 'DE', 'India': 'IN',
            'Japan': 'JP', 'Brazil': 'BR', 'Mexico': 'MX', 'Vietnam': 'VN',
            'Thailand': 'TH', 'Taiwan': 'TW'
        }
        
        supplier_name = f"{industry}_{country_codes[country]}_Supplier_{i:04d}"
        
        data.append({
            'supplier_id': i + 1,
            'supplier_name': supplier_name,
            'industry': industry,
            'country': country,
            'supplier_tier': tier,
            'financial_health_score': round(financial_health, 1),
            'delivery_performance': round(delivery_performance, 1),
            'quality_score': round(quality_score, 1),
            'price_volatility': round(price_volatility, 1),
            'geopolitical_risk': round(geopolitical_risk, 1),
            'weather_impact_score': round(weather_impact, 1),
            'lead_time_days': int(lead_time),
            'inventory_turnover': round(inventory_turnover, 1),
            'risk_score': round(risk_score, 1),
            
            # Additional realistic fields
            'years_in_business': np.random.randint(2, 50),
            'employee_count': int(np.random.lognormal(6, 1.5)),  # Log-normal for realistic distribution
            'annual_revenue_usd': int(np.random.lognormal(15, 1.8)),  # Revenue in USD
            'certifications': np.random.choice(['ISO9001', 'ISO14001', 'Multiple', 'None'], p=[0.3, 0.2, 0.3, 0.2]),
            'primary_product': f"{industry}_Component_{np.random.randint(1, 20)}",
            'backup_suppliers_available': np.random.randint(0, 6),
            'contract_flexibility_score': round(np.random.uniform(3, 9), 1),
            'esg_score': round(np.random.uniform(4, 8.5), 1),  # Environmental, Social, Governance
            'digital_maturity_level': np.random.choice(['Basic', 'Intermediate', 'Advanced'], p=[0.4, 0.4, 0.2])
        })
    
    df = pd.DataFrame(data)
    
    logger.info(f"Created realistic dataset with {len(df)} suppliers")
    logger.info(f"Countries: {sorted(df['country'].unique())}")
    logger.info(f"Industries: {sorted(df['industry'].unique())}")
    logger.info(f"Risk score range: {df['risk_score'].min():.1f} - {df['risk_score'].max():.1f}")
    logger.info(f"Risk score mean: {df['risk_score'].mean():.1f}")
    
    return df

if __name__ == "__main__":
    df = create_sample_real_dataset()
    
    # Save dataset
    df.to_csv('real_supply_chain_data.csv', index=False)
    print(f"\n🎉 Created realistic supply chain dataset!")
    print(f"📊 Records: {len(df)}")
    print(f"📈 Features: {len(df.columns)}")
    print(f"🎯 Risk scores: {df['risk_score'].min():.1f} - {df['risk_score'].max():.1f}")
    print(f"🌍 Countries: {len(df['country'].unique())}")
    print(f"🏭 Industries: {len(df['industry'].unique())}")
    print(f"\n📁 Saved to: real_supply_chain_data.csv")
    print(f"📋 Ready to use with: python main.py --train")