"""
Main application for Supply Chain Risk Prediction System

This is the entry point for training models, making predictions,
and running the complete ML pipeline.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.supply_chain_risk_prediction.data.synthetic_data import SyntheticDataGenerator
from src.supply_chain_risk_prediction.models.risk_scorer import SupplyChainRiskScorer
import pandas as pd
import numpy as np
from datetime import datetime
import logging

# Add project paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our modules
from models.risk_scorer import SupplyChainRiskScorer
from data.synthetic_data import SyntheticDataGenerator
from nlp.text_processor import SupplyChainNLP, create_sample_news_data

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main function to demonstrate the supply chain risk prediction system."""
    
    print("=" * 80)
    print("🚢 DYNAMIC SUPPLY CHAIN RISK PREDICTION SYSTEM - PHASE 4")
    print("=" * 80)
    print()
    
    # Step 1: Generate Synthetic Training Data
    print("📊 Step 1: Generating Synthetic Training Data")
    print("-" * 50)
    
    data_generator = SyntheticDataGenerator(seed=42)
    
    # Generate training data
    print("Generating training dataset...")
    train_data = data_generator.generate_comprehensive_dataset(n_samples=2000)
    
    print(f"✅ Generated training data: {train_data.shape}")
    print(f"   - Disruption rate: {train_data['disruption_occurred'].mean():.2%}")
    print(f"   - Average risk score: {train_data['risk_score'].mean():.3f}")
    print()
    
    # Step 2: Train Risk Scoring Models
    print("🤖 Step 2: Training AI/ML Risk Scoring Models")
    print("-" * 50)
    
    risk_scorer = SupplyChainRiskScorer(model_type='ensemble')
    
    print("Training ensemble models (RandomForest, XGBoost, Logistic Regression)...")
    training_results = risk_scorer.train(train_data, target_column='disruption_risk')
    
    print("✅ Model Training Results:")
    for model_name, metrics in training_results.items():
        print(f"   - {model_name}: Test Accuracy = {metrics['test_accuracy']:.3f}, CV Score = {metrics['cv_mean']:.3f}±{metrics['cv_std']:.3f}")
    print()
    
    # Step 3: Test Predictions on New Data
    print("🎯 Step 3: Testing Risk Predictions")
    print("-" * 50)
    
    # Generate test data
    test_data = data_generator.generate_comprehensive_dataset(n_samples=100)
    
    # Make predictions
    predictions = risk_scorer.predict_risk(test_data)
    composite_scores = risk_scorer.calculate_composite_risk_score(predictions)
    
    print("✅ Risk Prediction Results:")
    print(f"   - Test samples processed: {len(test_data)}")
    print(f"   - Average predicted risk: {composite_scores.mean():.3f}")
    print(f"   - High risk predictions (>0.7): {(composite_scores > 0.7).sum()}")
    print()
    
    # Show top risk predictions
    top_risks = test_data.copy()
    top_risks['predicted_risk'] = composite_scores
    top_risks = top_risks.nlargest(3, 'predicted_risk')
    
    print("🚨 Top 3 Highest Risk Predictions:")
    for idx, (_, row) in enumerate(top_risks.iterrows(), 1):
        print(f"   {idx}. Risk Score: {row['predicted_risk']:.3f}")
        print(f"      Location: {row['country']} - {row.get('origin_port', 'N/A')}")
        print(f"      Factors: Weather={row['weather_severity']:.1f}, Political={row['political_stability']:.1f}")
        print()
    
    # Step 4: NLP Text Analysis
    print("📝 Step 4: NLP Risk Signal Extraction")
    print("-" * 50)
    
    nlp_processor = SupplyChainNLP()
    
    # Process sample news articles
    sample_articles = create_sample_news_data()
    processed_articles = nlp_processor.process_news_articles(sample_articles)
    
    print(f"✅ Processed {len(processed_articles)} news articles")
    print(f"   - Average relevance score: {processed_articles['supply_chain_relevance'].mean():.3f}")
    print(f"   - Average risk score: {processed_articles['risk_score'].mean():.3f}")
    
    # Generate alerts from text analysis
    alerts = nlp_processor.generate_risk_alerts(processed_articles, risk_threshold=0.4)
    print(f"   - Generated {len(alerts)} risk alerts")
    print()
    
    # Show sample alerts
    if alerts:
        print("🚨 Sample Risk Alerts from News Analysis:")
        for i, alert in enumerate(alerts[:2], 1):
            print(f"   Alert {i}: {alert['severity']} Risk (Score: {alert['risk_score']:.3f})")
            print(f"      Locations: {', '.join(alert['locations']) if alert['locations'] else 'Global'}")
            print(f"      Risk Factors: {', '.join(alert['risk_factors'][:3])}")
            print(f"      Summary: {alert['summary'][:100]}...")
            print()
    
    # Step 5: Feature Importance Analysis
    print("📈 Step 5: Model Insights and Feature Importance")
    print("-" * 50)
    
    feature_importance = risk_scorer.get_feature_importance()
    
    print("✅ Top Risk Factors by Model:")
    for model_name, features in feature_importance.items():
        if features:
            top_features = sorted(features.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"   {model_name}:")
            for feature, importance in top_features:
                print(f"      - {feature}: {importance:.3f}")
            print()
    
    # Step 6: Summary Statistics
    print("📋 Step 6: System Performance Summary")
    print("-" * 50)
    
    print("✅ Phase 4 Implementation Status:")
    print("   ✓ Risk Scoring Models: Ensemble ML models trained and tested")
    print("   ✓ Synthetic Data Generation: Realistic historical data created")
    print("   ✓ NLP Pipeline: Text analysis for risk signal extraction")
    print("   ✓ Feature Engineering: Advanced risk factor computation")
    print("   ✓ Prediction System: Real-time risk scoring capability")
    print()
    
    print("🎯 Key Metrics:")
    print(f"   - Model Accuracy: {max([r['test_accuracy'] for r in training_results.values()]):.1%}")
    print(f"   - Data Points Processed: {len(train_data) + len(test_data):,}")
    print(f"   - Text Sources Analyzed: {len(processed_articles)}")
    print(f"   - Risk Alerts Generated: {len(alerts)}")
    print()
    
    print("🚀 Next Steps for Phase 5 & 6:")
    print("   - Build interactive dashboard UI")
    print("   - Implement real-time data feeds")
    print("   - Add geographic visualization")
    print("   - Integrate BL number lookup")
    print("   - Conduct end-to-end testing")
    print()
    
    print("=" * 80)
    print("✅ PHASE 4 DEMONSTRATION COMPLETE - 50% OF PROJECT MILESTONE ACHIEVED!")
    print("=" * 80)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Error running main application: {e}")
        import traceback
        traceback.print_exc()