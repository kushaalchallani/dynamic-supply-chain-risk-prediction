# Dynamic Supply Chain Risk Prediction System 🚀

AI-powered supply chain risk prediction with real-time analysis and interactive web interface.

## Quick Start

### Web Application (Recommended)
```bash
# Install dependencies
pip install -r requirements.txt

# Start the web application
python web_app.py

# Access the interface
# Main Dashboard: http://localhost:5000
# Chatbot Interface: http://localhost:5000/chatbot
# API Health: http://localhost:5000/api/health
```

### Command Line Interface
```bash
# Train models
python main.py --train

# Make predictions  
python main.py --predict

# Full pipeline
python main.py --all
```

Note on large files: this repo ignores generated artifacts and virtual environments (artifacts/, venv/, datasets, logs). After a fresh clone, please create a venv, install dependencies, and (optionally) regenerate model artifacts:

```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# (Optional) create minimal model artifacts locally
python retrain_model.py

# Run the web app
python web_app.py
```

## 🤝 Collaboration & Environment Sharing

To make APIs work for everyone without committing secrets:

- Copy `.env.example` to `.env` and fill in your keys/knobs locally.
- Real `.env` files are gitignored; commit only `.env.example`.
- The app loads `.env` automatically (dotenv) when starting `web_app.py`.

### For Colab users

1) Install dependencies and create a `.env` from the example:

```python
!pip install -r requirements.txt

from pathlib import Path
template = Path('.env.example').read_text()
env = template.replace('your_newsapi_key_here', '<NEWSAPI_KEY>') \
			 .replace('your_stormglass_key_here', '<STORMGLASS_API_KEY>')
Path('.env').write_text(env)
```

2) Run the Flask app (binds to 0.0.0.0:5000 by default):

```python
!python web_app.py
```

3) (Optional) Expose a public URL with ngrok to access the API from your machine:

```python
!pip install pyngrok
from pyngrok import ngrok
public_url = ngrok.connect(5000)
public_url
```

Environment variables you may want to set in `.env`:
- LATENCY_PAD_ENABLE, LATENCY_MIN_S, LATENCY_MAX_S (controls UX think-time)
- NEWSAPI_KEY (optional), STORMGLASS_API_KEY (optional)
- ROUTE_FAST_DEADLINE_S, ROUTE_FULL_DEADLINE_S, and per-source timeouts


## 🏗️ Project Architecture

```
dynamic-supply-chain-risk-prediction/
├── 📁 src/                              # Core ML pipeline
├── 📁 static/ & templates/              # Web interface
├── 📁 artifacts/                        # Trained models & data
├── 🐍 web_app.py                       # Flask web application  
├── 🐍 main.py                          # CLI interface
├── 🐍 prediction_wrapper.py            # Model integration
├── 📋 requirements.txt                  # Dependencies
└── 📊 real_supply_chain_data.csv       # Training dataset
```

## ✅ Key Features

**🤖 AI/ML Capabilities:**
- Ensemble ML models (Random Forest, XGBoost)
- Real-time risk scoring (0-100 scale)
- Advanced feature engineering
- Categorical encoding & data preprocessing

**🌐 Web Interface:**
- Interactive dashboard with charts
- Real-time supplier risk analysis
- AI-powered chatbot for supply chain queries
- REST API endpoints for integration

**📊 Risk Assessment:**
- Multi-factor risk analysis
- Geopolitical & weather risk integration
- Supplier performance metrics
- Financial health scoring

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