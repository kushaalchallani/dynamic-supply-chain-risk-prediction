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
class SafeEncodingFilter(logging.Filter):
    """Filter to strip/replace characters not encodable by the console encoding."""
    def __init__(self, encoding: str = 'utf-8'):
        super().__init__()
        self.encoding = encoding or 'utf-8'
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            # Attempt to encode; if it fails, replace with safe representation
            record.msg = str(record.msg).encode(self.encoding, errors='ignore').decode(self.encoding, errors='ignore')
        except Exception:
            try:
                record.msg = str(record.msg).encode('ascii', errors='ignore').decode('ascii', errors='ignore')
            except Exception:
                pass
        return True

# Build handlers explicitly to control encodings
console_encoding = getattr(sys.stdout, 'encoding', None) or 'utf-8'
stream_handler = logging.StreamHandler(sys.stdout)
try:
    # Python 3.9+ supports encoding on FileHandler only; StreamHandler ignores it.
    # We'll attach a filter instead to sanitize messages.
    stream_handler.addFilter(SafeEncodingFilter(console_encoding))
except Exception:
    pass

file_handler = logging.FileHandler(log_filepath, encoding='utf-8')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s',
    handlers=[
        file_handler,
        stream_handler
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
