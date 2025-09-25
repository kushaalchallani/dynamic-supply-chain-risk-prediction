import os
import sys
import json
import yaml
import joblib
import pickle
from pathlib import Path
from typing import Any
import pandas as pd
from box import ConfigBox
from box.exceptions import BoxValueError
from ensure import ensure_annotations
from supply_chain_risk_prediction.logging import logger


@ensure_annotations
def read_yaml(path_to_yaml: Path) -> ConfigBox:
    """Read YAML file and returns ConfigBox object
    
    Args:
        path_to_yaml (Path): path to yaml file
        
    Returns:
        ConfigBox: ConfigBox object
    """
    try:
        with open(path_to_yaml, 'r') as yaml_file:
            content = yaml.safe_load(yaml_file)
            logger.info(f"YAML file '{path_to_yaml}' loaded successfully")
            return ConfigBox(content)
    except BoxValueError:
        raise ValueError("YAML file is empty")
    except Exception as e:
        logger.error(f"Error reading YAML file: {e}")
        raise e


@ensure_annotations
def create_directories(path_to_directories: list, verbose=True):
    """Create list of directories
    
    Args:
        path_to_directories (list): list of path of directories
        verbose (bool, optional): ignore if multiple dirs is to be created. Defaults to True.
    """
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logger.info(f"Created directory at: {path}")


@ensure_annotations
def save_json(path: Path, data: dict):
    """Save JSON data
    
    Args:
        path (Path): path to json file
        data (dict): data to be saved in json file
    """
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
        logger.info(f"JSON file saved at: {path}")
    except Exception as e:
        logger.error(f"Error saving JSON file: {e}")
        raise e


@ensure_annotations
def load_json(path: Path) -> ConfigBox:
    """Load JSON files data
    
    Args:
        path (Path): path to json file
        
    Returns:
        ConfigBox: data as class attributes instead of dict
    """
    try:
        with open(path) as f:
            content = json.load(f)
        logger.info(f"JSON file loaded from: {path}")
        return ConfigBox(content)
    except Exception as e:
        logger.error(f"Error loading JSON file: {e}")
        raise e


@ensure_annotations
def save_bin(data: Any, path: Path):
    """Save binary file using joblib
    
    Args:
        data (Any): data to be saved as binary
        path (Path): path to binary file
    """
    try:
        joblib.dump(value=data, filename=path)
        logger.info(f"Binary file saved at: {path}")
    except Exception as e:
        logger.error(f"Error saving binary file: {e}")
        raise e


@ensure_annotations
def load_bin(path: Path) -> Any:
    """Load binary data using joblib
    
    Args:
        path (Path): path to binary file
        
    Returns:
        Any: object stored in the file
    """
    try:
        data = joblib.load(path)
        logger.info(f"Binary file loaded from: {path}")
        return data
    except Exception as e:
        logger.error(f"Error loading binary file: {e}")
        raise e


@ensure_annotations
def get_size(path: Path) -> str:
    """Get size in KB of a file
    
    Args:
        path (Path): path of the file
        
    Returns:
        str: size in KB
    """
    try:
        size_in_kb = round(os.path.getsize(path) / 1024)
        return f"~ {size_in_kb} KB"
    except Exception as e:
        logger.error(f"Error getting file size: {e}")
        return "Unknown size"


@ensure_annotations
def save_csv(data: pd.DataFrame, path: Path):
    """Save DataFrame as CSV file
    
    Args:
        data (pd.DataFrame): dataframe to be saved
        path (Path): path to csv file
    """
    try:
        data.to_csv(path, index=False)
        logger.info(f"CSV file saved at: {path}")
    except Exception as e:
        logger.error(f"Error saving CSV file: {e}")
        raise e


@ensure_annotations
def load_csv(path: Path) -> pd.DataFrame:
    """Load CSV file as DataFrame
    
    Args:
        path (Path): path to csv file
        
    Returns:
        pd.DataFrame: loaded dataframe
    """
    try:
        data = pd.read_csv(path)
        logger.info(f"CSV file loaded from: {path}")
        return data
    except Exception as e:
        logger.error(f"Error loading CSV file: {e}")
        raise e


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic data cleaning operations
    
    Args:
        df (pd.DataFrame): input dataframe
        
    Returns:
        pd.DataFrame: cleaned dataframe
    """
    try:
        # Remove duplicates
        initial_shape = df.shape
        df_cleaned = df.drop_duplicates()
        
        if df_cleaned.shape[0] != initial_shape[0]:
            logger.info(f"Removed {initial_shape[0] - df_cleaned.shape[0]} duplicate rows")
        
        # Remove rows with all NaN values
        df_cleaned = df_cleaned.dropna(how='all')
        
        logger.info(f"Data cleaning completed. Shape: {df_cleaned.shape}")
        return df_cleaned
        
    except Exception as e:
        logger.error(f"Error cleaning data: {e}")
        raise e


def validate_file_exists(file_path: Path) -> bool:
    """Validate if file exists
    
    Args:
        file_path (Path): path to file
        
    Returns:
        bool: True if file exists, False otherwise
    """
    exists = os.path.exists(file_path)
    if not exists:
        logger.warning(f"File does not exist: {file_path}")
    return exists


def get_file_extension(file_path: Path) -> str:
    """Get file extension
    
    Args:
        file_path (Path): path to file
        
    Returns:
        str: file extension
    """
    return os.path.splitext(file_path)[1].lower()


def create_directory_structure(base_path: Path, structure: dict):
    """Create nested directory structure
    
    Args:
        base_path (Path): base path where structure should be created
        structure (dict): nested dictionary representing directory structure
    """
    try:
        for key, value in structure.items():
            current_path = os.path.join(base_path, key)
            os.makedirs(current_path, exist_ok=True)
            
            if isinstance(value, dict) and value:
                create_directory_structure(current_path, value)
                
        logger.info(f"Directory structure created at: {base_path}")
    except Exception as e:
        logger.error(f"Error creating directory structure: {e}")
        raise e


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format
    
    Args:
        size_bytes (int): size in bytes
        
    Returns:
        str: formatted size string
    """
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.1f}{size_names[i]}"


def log_system_info():
    """Log system information"""
    try:
        import platform
        import psutil
        
        logger.info("System Information:")
        logger.info(f"Platform: {platform.platform()}")
        logger.info(f"Python Version: {platform.python_version()}")
        logger.info(f"CPU Count: {psutil.cpu_count()}")
        logger.info(f"Memory: {format_file_size(psutil.virtual_memory().total)}")
        
    except ImportError:
        logger.warning("psutil not available. Skipping detailed system info.")
        logger.info(f"Platform: {sys.platform}")
        logger.info(f"Python Version: {sys.version}")
    except Exception as e:
        logger.error(f"Error logging system info: {e}")


def setup_logging_directory(log_dir: str = "logs"):
    """Setup logging directory with proper permissions
    
    Args:
        log_dir (str): logging directory path
    """
    try:
        os.makedirs(log_dir, exist_ok=True)
        logger.info(f"Logging directory setup: {log_dir}")
    except Exception as e:
        logger.error(f"Error setting up logging directory: {e}")
        raise e
