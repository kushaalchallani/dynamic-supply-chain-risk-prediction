# Dynamic Supply Chain Risk Prediction - Phase 4 ✅

This project implements AI/ML models for dynamic supply chain risk prediction with a professional, organized structure.

## 🏗️ Project Structure

```
supply_chain_risk_prediction/
├── src/
│   └── supply_chain_risk_prediction/
│       ├── components/          # ML pipeline components
│       ├── models/              # ML model implementations
│       │   ├── risk_scorer.py   # ✅ Core risk scoring model
│       │   ├── anomaly_detector.py
│       │   ├── nlp_analyzer.py  # ✅ NLP pipeline
│       │   └── geolocation_tagger.py
│       ├── data/                # Data processing modules
│       │   ├── synthetic_data.py # ✅ Synthetic data generation
│       │   └── data_loader.py
│       ├── utils/               # Utility functions
│       ├── config/              # Configuration management
│       └── pipelines/           # Training & prediction pipelines
├── config/
│   └── config.yaml             # ✅ Configuration file
├── params.yaml                 # ✅ Model hyperparameters
├── artifacts/                  # Generated data and models
├── research/                   # Jupyter notebooks for experiments
├── templates/                  # Web UI templates (Phase 5)
├── static/                     # Static web assets (Phase 5)
├── main.py                     # ✅ Main application entry point
├── app.py                      # Web application (Phase 5)
└── requirements.txt            # ✅ Python dependencies
```



### ✅ **Completed Components:**

1. **🏗️ Project Structure** - Professional, organized directory structure
2. **🤖 Risk Scoring Model** - Ensemble ML model with RandomForest, XGBoost, Logistic Regression
3. **📊 Synthetic Data Generation** - Realistic historical disruption data (5,000+ samples)
4. **📝 NLP Pipeline** - Text analysis for extracting risk signals from news/social media

### 🎯 **Key Features Implemented:**

**AI/ML Models:**
- Multi-algorithm ensemble risk scoring
- Advanced feature engineering (weather, geopolitical, supplier, trade)
- Cross-validation and performance metrics
- Model persistence and loading

**Synthetic Data Generation:**
- Weather events (typhoons, hurricanes, floods)  
- Geopolitical risks (trade wars, sanctions)
- Supplier information (tiers, reliability, financial health)
- Trade data (ports, routes, BL numbers, volumes)
- Impact estimation (delay hours, financial impact)

**NLP Pipeline:**
- Keyword extraction with risk categorization
- Sentiment analysis (TextBlob + VADER)
- Location extraction and geographic tagging
- Supply chain relevance scoring
- Automated risk alert generation

**Configuration Management:**
- YAML-based configuration system
- Parameterized model hyperparameters
- Structured artifact management

## 🚀 **Quick Start**

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Complete System
```bash
python main.py
```

This will:
- Generate synthetic training data (5,000 samples)
- Train ensemble ML models  
- Demonstrate risk predictions
- Show feature importance analysis
- Save models to `artifacts/` folder

### 3. Key Outputs
- **Training Data**: `artifacts/train_data.csv`
- **Trained Models**: `artifacts/trained_risk_scorer.pkl` 
- **Test Results**: Console output with accuracy metrics
- **Sample Predictions**: Risk scores for sample shipments

## 📈 **System Capabilities**

### Risk Scoring
- **Weather Risk**: Typhoons, hurricanes, flood severity
- **Geopolitical Risk**: Trade wars, political stability, sanctions
- **Supplier Risk**: Tier levels, financial health, reliability
- **Operational Risk**: Port congestion, shipping distance
- **Economic Risk**: GDP growth, currency volatility

### ML Models
- **Random Forest**: Feature importance and robust predictions
- **XGBoost**: Gradient boosting for complex patterns
- **Logistic Regression**: Interpretable linear relationships
- **Ensemble**: Combined predictions from all models

### Data Features
- **Geographic**: Major ports, shipping routes, distances
- **Temporal**: Seasonal patterns, weekend effects
- **Trade**: BL numbers, commodity types, volumes
- **Impact**: Delay hours, financial losses, disruption severity

## 🔮 **Next Steps (Remaining 50%)**

### Phase 4 Remaining Tasks:
5. **Anomaly Detection System** - Identify unusual shipping/trade patterns
6. **Geolocation Tagging** - Geographic event mapping
7. **Impact Estimation Logic** - Advanced delay and cost calculation
8. **Testing & Validation** - Comprehensive test suite

### Phase 5: Front-End UI
- Real-time dashboard
- Interactive supply chain maps
- BL number lookup
- Alert visualization

### Phase 6: Testing & Validation
- End-to-end testing
- Scenario simulation
- Performance validation

## 🎯 **Usage Examples**

```python
# Generate synthetic data
from src.supply_chain_risk_prediction.data.synthetic_data import SyntheticDataGenerator
generator = SyntheticDataGenerator()
data = generator.generate_comprehensive_dataset(n_samples=1000)

# Train risk scoring model
from src.supply_chain_risk_prediction.models.risk_scorer import SupplyChainRiskScorer  
scorer = SupplyChainRiskScorer(model_type='ensemble')
results = scorer.train(data, target_column='disruption_risk')

# Make predictions
predictions = scorer.predict_risk(new_data)
risk_scores = scorer.calculate_composite_risk_score(predictions)
```

## 📝 **Configuration**

Modify `config/config.yaml` and `params.yaml` to customize:
- Model hyperparameters
- Risk scoring weights  
- Alert thresholds
- Data generation parameters

---

**🎉 Ready for Phase 5 (UI Development) and Phase 6 (Testing & Validation)!**