# Dynamic Supply Chain Risk Prediction - Project Structure

## 🏗️ Clean Project Architecture

```
dynamic-supply-chain-risk-prediction/
├── 📁 src/                              # Main source code
│   └── supply_chain_risk_prediction/    # Core ML pipeline
│       ├── components/                  # ML components
│       ├── pipelines/                   # Training & prediction pipelines
│       ├── config/                      # Configuration management
│       ├── entity/                      # Data entities
│       └── utils/                       # Utility functions
├── 📁 static/                           # Web assets
│   ├── css/                            # Stylesheets
│   └── js/                             # JavaScript files
├── 📁 templates/                        # HTML templates
├── 📁 config/                           # Configuration files
├── 📁 artifacts/                        # Trained models & data
│   ├── model_trainer/                  # Trained ML models
│   └── data_transformation/            # Preprocessors & encoders
├── 📁 venv/                            # Virtual environment
├── 🐍 web_app.py                       # Main Flask web application
├── 🐍 main.py                          # CLI training interface
├── 🐍 prediction_wrapper.py            # Model wrapper for web app
├── 📋 requirements.txt                  # Python dependencies
├── 📄 README.md                         # Project documentation
├── 📄 setup.py                          # Package setup
├── 📄 params.yaml                       # ML parameters
├── 🐳 Dockerfile                        # Docker configuration
└── 📊 real_supply_chain_data.csv       # Training dataset
```

## 🚀 Quick Start

### 1. Web Application (Recommended)
```bash
# Start the Flask web app
python web_app.py
# Access: http://localhost:5000
```

### 2. Command Line Interface
```bash
# Train models
python main.py --train

# Make predictions  
python main.py --predict

# Full pipeline
python main.py --all
```

## 🎯 Key Components

- **Web Interface**: Full-featured Flask application with REST API
- **ML Pipeline**: Comprehensive risk prediction system
- **Real-time Data**: Live supplier risk assessment
- **Interactive Chat**: AI-powered supply chain analysis
- **Model Training**: Automated ML model training and evaluation

## 🔧 Architecture Benefits

✅ **Clean Structure**: Organized codebase with clear separation of concerns  
✅ **Production Ready**: Flask web app with proper error handling  
✅ **Scalable**: Modular components that can be extended  
✅ **User Friendly**: Both web interface and CLI options  
✅ **Model Flexibility**: Easy to swap and update ML models  