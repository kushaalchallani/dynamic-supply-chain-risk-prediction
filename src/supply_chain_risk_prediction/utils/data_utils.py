import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from supply_chain_risk_prediction.logging import logger


def load_and_validate_data(file_path: str) -> pd.DataFrame:
    """Load and validate data from CSV file
    
    Args:
        file_path (str): path to CSV file
        
    Returns:
        pd.DataFrame: loaded and validated dataframe
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully. Shape: {df.shape}")
        
        # Basic validation
        if df.empty:
            raise ValueError("Loaded dataframe is empty")
        
        # Log basic info
        logger.info(f"Columns: {df.columns.tolist()}")
        logger.info(f"Data types:\n{df.dtypes}")
        logger.info(f"Missing values:\n{df.isnull().sum()}")
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise e


def detect_outliers(df: pd.DataFrame, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
    """Detect outliers in specified columns
    
    Args:
        df (pd.DataFrame): input dataframe
        columns (List[str]): columns to check for outliers
        method (str): method to detect outliers ('iqr' or 'zscore')
        
    Returns:
        pd.DataFrame: dataframe with outlier indicators
    """
    try:
        df_copy = df.copy()
        outlier_columns = []
        
        for col in columns:
            if col not in df.columns:
                logger.warning(f"Column '{col}' not found in dataframe")
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > 3
                
            else:
                raise ValueError("Method must be 'iqr' or 'zscore'")
            
            outlier_col_name = f"{col}_outlier"
            df_copy[outlier_col_name] = outliers
            outlier_columns.append(outlier_col_name)
            
            outlier_count = outliers.sum()
            outlier_percentage = (outlier_count / len(df)) * 100
            logger.info(f"Column '{col}': {outlier_count} outliers ({outlier_percentage:.2f}%)")
        
        logger.info(f"Outlier detection completed for {len(columns)} columns")
        return df_copy
        
    except Exception as e:
        logger.error(f"Error detecting outliers: {e}")
        raise e


def handle_missing_values(df: pd.DataFrame, 
                         strategy: Dict[str, str] = None,
                         fill_values: Dict[str, Any] = None) -> pd.DataFrame:
    """Handle missing values in dataframe
    
    Args:
        df (pd.DataFrame): input dataframe
        strategy (Dict[str, str]): strategy for each column ('mean', 'median', 'mode', 'drop', 'forward_fill')
        fill_values (Dict[str, Any]): specific values to fill for each column
        
    Returns:
        pd.DataFrame: dataframe with handled missing values
    """
    try:
        df_copy = df.copy()
        initial_shape = df_copy.shape
        
        if strategy is None:
            strategy = {}
        if fill_values is None:
            fill_values = {}
        
        # Handle specific fill values first
        for col, value in fill_values.items():
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].fillna(value)
                logger.info(f"Filled missing values in '{col}' with {value}")
        
        # Handle columns with strategies
        for col, strat in strategy.items():
            if col not in df_copy.columns:
                logger.warning(f"Column '{col}' not found in dataframe")
                continue
                
            if strat == 'mean':
                if df_copy[col].dtype in ['int64', 'float64']:
                    df_copy[col] = df_copy[col].fillna(df_copy[col].mean())
                else:
                    logger.warning(f"Cannot apply mean to non-numeric column '{col}'")
                    
            elif strat == 'median':
                if df_copy[col].dtype in ['int64', 'float64']:
                    df_copy[col] = df_copy[col].fillna(df_copy[col].median())
                else:
                    logger.warning(f"Cannot apply median to non-numeric column '{col}'")
                    
            elif strat == 'mode':
                mode_value = df_copy[col].mode()
                if not mode_value.empty:
                    df_copy[col] = df_copy[col].fillna(mode_value.iloc[0])
                    
            elif strat == 'forward_fill':
                df_copy[col] = df_copy[col].fillna(method='ffill')
                
            elif strat == 'drop':
                df_copy = df_copy.dropna(subset=[col])
        
        logger.info(f"Missing value handling completed. Shape: {initial_shape} -> {df_copy.shape}")
        return df_copy
        
    except Exception as e:
        logger.error(f"Error handling missing values: {e}")
        raise e


def encode_categorical_features(df: pd.DataFrame, 
                              columns: List[str],
                              method: str = 'label') -> Tuple[pd.DataFrame, Dict]:
    """Encode categorical features
    
    Args:
        df (pd.DataFrame): input dataframe
        columns (List[str]): columns to encode
        method (str): encoding method ('label', 'onehot')
        
    Returns:
        Tuple[pd.DataFrame, Dict]: encoded dataframe and encoders
    """
    try:
        df_copy = df.copy()
        encoders = {}
        
        for col in columns:
            if col not in df.columns:
                logger.warning(f"Column '{col}' not found in dataframe")
                continue
            
            if method == 'label':
                le = LabelEncoder()
                df_copy[col] = le.fit_transform(df_copy[col].astype(str))
                encoders[col] = le
                logger.info(f"Label encoded column '{col}' with {len(le.classes_)} unique values")
                
            elif method == 'onehot':
                dummies = pd.get_dummies(df_copy[col], prefix=col)
                df_copy = pd.concat([df_copy.drop(col, axis=1), dummies], axis=1)
                encoders[col] = dummies.columns.tolist()
                logger.info(f"One-hot encoded column '{col}' into {len(dummies.columns)} columns")
        
        logger.info(f"Categorical encoding completed for {len(columns)} columns")
        return df_copy, encoders
        
    except Exception as e:
        logger.error(f"Error encoding categorical features: {e}")
        raise e


def scale_numerical_features(df: pd.DataFrame, 
                           columns: List[str],
                           method: str = 'standard') -> Tuple[pd.DataFrame, Any]:
    """Scale numerical features
    
    Args:
        df (pd.DataFrame): input dataframe
        columns (List[str]): columns to scale
        method (str): scaling method ('standard', 'minmax')
        
    Returns:
        Tuple[pd.DataFrame, Any]: scaled dataframe and scaler object
    """
    try:
        df_copy = df.copy()
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError("Method must be 'standard' or 'minmax'")
        
        # Validate columns exist and are numeric
        valid_columns = []
        for col in columns:
            if col not in df.columns:
                logger.warning(f"Column '{col}' not found in dataframe")
                continue
            if df[col].dtype not in ['int64', 'float64']:
                logger.warning(f"Column '{col}' is not numeric, skipping scaling")
                continue
            valid_columns.append(col)
        
        if valid_columns:
            df_copy[valid_columns] = scaler.fit_transform(df_copy[valid_columns])
            logger.info(f"Scaled {len(valid_columns)} columns using {method} scaling")
        else:
            logger.warning("No valid columns found for scaling")
            scaler = None
        
        return df_copy, scaler
        
    except Exception as e:
        logger.error(f"Error scaling features: {e}")
        raise e


def split_features_target(df: pd.DataFrame, 
                         target_column: str,
                         test_size: float = 0.2,
                         random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split data into features and target, then train/test
    
    Args:
        df (pd.DataFrame): input dataframe
        target_column (str): name of target column
        test_size (float): proportion of test set
        random_state (int): random state for reproducibility
        
    Returns:
        Tuple: X_train, X_test, y_train, y_test
    """
    try:
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataframe")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        logger.info(f"Data split completed:")
        logger.info(f"X_train shape: {X_train.shape}")
        logger.info(f"X_test shape: {X_test.shape}")
        logger.info(f"y_train shape: {y_train.shape}")
        logger.info(f"y_test shape: {y_test.shape}")
        
        return X_train, X_test, y_train, y_test
        
    except Exception as e:
        logger.error(f"Error splitting data: {e}")
        raise e


def generate_feature_statistics(df: pd.DataFrame) -> Dict[str, Dict]:
    """Generate comprehensive statistics for all features
    
    Args:
        df (pd.DataFrame): input dataframe
        
    Returns:
        Dict[str, Dict]: statistics for each column
    """
    try:
        stats = {}
        
        for col in df.columns:
            col_stats = {
                'dtype': str(df[col].dtype),
                'null_count': int(df[col].isnull().sum()),
                'null_percentage': float((df[col].isnull().sum() / len(df)) * 100),
                'unique_count': int(df[col].nunique())
            }
            
            if df[col].dtype in ['int64', 'float64']:
                col_stats.update({
                    'mean': float(df[col].mean()),
                    'median': float(df[col].median()),
                    'std': float(df[col].std()),
                    'min': float(df[col].min()),
                    'max': float(df[col].max()),
                    'q1': float(df[col].quantile(0.25)),
                    'q3': float(df[col].quantile(0.75))
                })
            else:
                # For categorical columns
                mode_value = df[col].mode()
                col_stats.update({
                    'mode': str(mode_value.iloc[0]) if not mode_value.empty else None,
                    'top_values': df[col].value_counts().head(5).to_dict()
                })
            
            stats[col] = col_stats
        
        logger.info(f"Feature statistics generated for {len(df.columns)} columns")
        return stats
        
    except Exception as e:
        logger.error(f"Error generating feature statistics: {e}")
        raise e


def detect_data_drift(df1: pd.DataFrame, df2: pd.DataFrame, columns: List[str] = None) -> Dict:
    """Simple data drift detection between two datasets
    
    Args:
        df1 (pd.DataFrame): reference dataset
        df2 (pd.DataFrame): comparison dataset
        columns (List[str]): columns to compare, if None compare all common columns
        
    Returns:
        Dict: drift detection results
    """
    try:
        if columns is None:
            columns = list(set(df1.columns) & set(df2.columns))
        
        drift_results = {}
        
        for col in columns:
            if col not in df1.columns or col not in df2.columns:
                logger.warning(f"Column '{col}' not found in both dataframes")
                continue
            
            result = {
                'column': col,
                'dtype': str(df1[col].dtype),
                'drift_detected': False,
                'metrics': {}
            }
            
            if df1[col].dtype in ['int64', 'float64']:
                # Statistical tests for numerical columns
                mean_diff = abs(df1[col].mean() - df2[col].mean())
                std_diff = abs(df1[col].std() - df2[col].std())
                
                result['metrics'] = {
                    'mean_diff': float(mean_diff),
                    'std_diff': float(std_diff),
                    'mean_drift': float(mean_diff / df1[col].std()) > 0.1,  # Simple threshold
                    'std_drift': float(std_diff / df1[col].std()) > 0.1
                }
                
                result['drift_detected'] = result['metrics']['mean_drift'] or result['metrics']['std_drift']
                
            else:
                # Distribution comparison for categorical columns
                dist1 = df1[col].value_counts(normalize=True)
                dist2 = df2[col].value_counts(normalize=True)
                
                # Simple distribution difference
                common_values = set(dist1.index) & set(dist2.index)
                if common_values:
                    dist_diff = sum(abs(dist1.get(val, 0) - dist2.get(val, 0)) for val in common_values)
                    result['metrics']['distribution_diff'] = float(dist_diff)
                    result['drift_detected'] = dist_diff > 0.1  # Simple threshold
                
            drift_results[col] = result
        
        logger.info(f"Data drift detection completed for {len(columns)} columns")
        return drift_results
        
    except Exception as e:
        logger.error(f"Error detecting data drift: {e}")
        raise e


def create_data_quality_report(df: pd.DataFrame) -> Dict:
    """Create comprehensive data quality report
    
    Args:
        df (pd.DataFrame): input dataframe
        
    Returns:
        Dict: data quality report
    """
    try:
        report = {
            'overview': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'total_cells': len(df) * len(df.columns),
                'missing_cells': int(df.isnull().sum().sum()),
                'missing_percentage': float((df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100)
            },
            'columns': {},
            'quality_score': 0.0
        }
        
        # Column-wise analysis
        for col in df.columns:
            col_report = {
                'dtype': str(df[col].dtype),
                'missing_count': int(df[col].isnull().sum()),
                'missing_percentage': float((df[col].isnull().sum() / len(df)) * 100),
                'unique_count': int(df[col].nunique()),
                'duplicate_count': int(len(df) - len(df[col].drop_duplicates())),
                'quality_issues': []
            }
            
            # Identify quality issues
            if col_report['missing_percentage'] > 50:
                col_report['quality_issues'].append('high_missing_values')
            
            if col_report['unique_count'] == 1:
                col_report['quality_issues'].append('constant_value')
            
            if df[col].dtype == 'object':
                # Check for mixed data types in string columns
                numeric_count = pd.to_numeric(df[col], errors='coerce').notna().sum()
                if 0 < numeric_count < len(df[col].dropna()):
                    col_report['quality_issues'].append('mixed_data_types')
            
            report['columns'][col] = col_report
        
        # Calculate overall quality score (0-100)
        quality_factors = []
        
        # Factor 1: Missing data (0-30 points)
        missing_penalty = min(report['overview']['missing_percentage'], 30)
        quality_factors.append(30 - missing_penalty)
        
        # Factor 2: Column quality (0-40 points)
        problematic_columns = sum(1 for col_data in report['columns'].values() if col_data['quality_issues'])
        column_quality = max(0, 40 - (problematic_columns / len(df.columns)) * 40)
        quality_factors.append(column_quality)
        
        # Factor 3: Data completeness (0-30 points)
        completeness = 30 * (1 - report['overview']['missing_percentage'] / 100)
        quality_factors.append(completeness)
        
        report['quality_score'] = sum(quality_factors)
        
        logger.info(f"Data quality report generated. Quality score: {report['quality_score']:.2f}/100")
        return report
        
    except Exception as e:
        logger.error(f"Error creating data quality report: {e}")
        raise e
