import os
import sys
import logging
from datetime import datetime
from pathlib import Path

# Create logs directory
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)

# Generate log filename with timestamp
log_filename = f"supply_chain_risk_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"
log_filepath = os.path.join(log_dir, log_filename)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filepath),
        logging.StreamHandler(sys.stdout)
    ]
)

# Create logger
logger = logging.getLogger("SupplyChainRiskPrediction")

# Log the initialization
logger.info("="*60)
logger.info("Supply Chain Risk Prediction System - Logging Initialized")
logger.info("="*60)
logger.info(f"Log file: {log_filepath}")
logger.info(f"Python version: {sys.version}")
logger.info(f"Working directory: {os.getcwd()}")
logger.info("="*60)
