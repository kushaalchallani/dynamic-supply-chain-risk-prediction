"""
Google Cloud Vertex AI Database Integration for Supply Chain Risk Prediction
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import asyncio

# Try to import Google Cloud libraries
try:
    from google.cloud import aiplatform
    from google.cloud import storage
    from google.cloud import firestore
    from google.cloud import bigquery
    VERTEX_AI_AVAILABLE = True
except ImportError:
    VERTEX_AI_AVAILABLE = False
    logging.warning("Google Cloud libraries not available. Using local storage fallback.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SupplierRiskRecord:
    """Standardized supplier risk record for cloud storage"""
    supplier_id: str
    supplier_name: str
    country: str
    supplier_tier: str
    risk_score: float
    prediction_timestamp: str
    model_version: str
    confidence_score: float
    feature_values: Dict[str, Any]
    weather_risk_data: Optional[Dict[str, Any]] = None
    nlp_analysis: Optional[Dict[str, Any]] = None
    genai_insights: Optional[Dict[str, Any]] = None

class VertexAIDataManager:
    """
    Advanced Cloud Data Management using Google Cloud Vertex AI and associated services
    
    Provides scalable data storage, retrieval, and management capabilities
    for supply chain risk prediction system.
    """
    
    def __init__(self, project_id: Optional[str] = None, region: str = "us-central1"):
        """
        Initialize Vertex AI Data Manager
        
        Args:
            project_id: Google Cloud project ID
            region: Google Cloud region
        """
        self.project_id = project_id or os.getenv('GOOGLE_CLOUD_PROJECT')
        self.region = region
        self.use_local_fallback = True  # Default to local storage for demo
        
        if self.project_id and VERTEX_AI_AVAILABLE:
            self._initialize_cloud_services()
        else:
            logger.info("🏠 Using local storage fallback for demo purposes")
            self._initialize_local_storage()
    
    def _initialize_cloud_services(self):
        """Initialize Google Cloud services"""
        try:
            # Initialize Vertex AI
            aiplatform.init(project=self.project_id, location=self.region)
            
            # Initialize other Google Cloud services
            self.storage_client = storage.Client(project=self.project_id)
            self.firestore_client = firestore.Client(project=self.project_id)
            self.bigquery_client = bigquery.Client(project=self.project_id)
            
            # Set up storage bucket
            self.bucket_name = f"{self.project_id}-supply-chain-risk-data"
            self.bucket = self._get_or_create_bucket(self.bucket_name)
            
            # Set up Firestore collection
            self.firestore_collection = "supply_chain_risks"
            
            # Set up BigQuery dataset and table
            self.bq_dataset_id = "supply_chain_analytics"
            self.bq_table_id = "risk_predictions"
            self._setup_bigquery_resources()
            
            self.use_local_fallback = False
            logger.info("✅ Google Cloud Vertex AI services initialized successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize Google Cloud services: {str(e)}")
            logger.info("🏠 Falling back to local storage")
            self._initialize_local_storage()
    
    def _initialize_local_storage(self):
        """Initialize local storage fallback"""
        import os
        
        self.local_storage_path = "artifacts/cloud_storage_fallback"
        os.makedirs(self.local_storage_path, exist_ok=True)
        os.makedirs(f"{self.local_storage_path}/supplier_data", exist_ok=True)
        os.makedirs(f"{self.local_storage_path}/predictions", exist_ok=True)
        os.makedirs(f"{self.local_storage_path}/analytics", exist_ok=True)
        
        logger.info(f"📁 Local storage initialized at: {self.local_storage_path}")
    
    def _get_or_create_bucket(self, bucket_name: str):
        """Get or create Google Cloud Storage bucket"""
        try:
            bucket = self.storage_client.bucket(bucket_name)
            if not bucket.exists():
                bucket = self.storage_client.create_bucket(bucket_name, location=self.region)
                logger.info(f"📦 Created storage bucket: {bucket_name}")
            return bucket
        except Exception as e:
            logger.error(f"❌ Failed to create bucket {bucket_name}: {str(e)}")
            return None
    
    def _setup_bigquery_resources(self):
        """Set up BigQuery dataset and tables"""
        try:
            # Create dataset if not exists
            dataset_ref = self.bigquery_client.dataset(self.bq_dataset_id)
            try:
                self.bigquery_client.get_dataset(dataset_ref)
                logger.info(f"📊 BigQuery dataset exists: {self.bq_dataset_id}")
            except Exception:
                dataset = bigquery.Dataset(dataset_ref)
                dataset.location = self.region
                dataset = self.bigquery_client.create_dataset(dataset)
                logger.info(f"📊 Created BigQuery dataset: {self.bq_dataset_id}")
            
            # Create risk predictions table schema
            self._create_risk_predictions_table()
            
        except Exception as e:
            logger.error(f"❌ Failed to setup BigQuery resources: {str(e)}")
    
    def _create_risk_predictions_table(self):
        """Create BigQuery table for risk predictions"""
        table_ref = self.bigquery_client.dataset(self.bq_dataset_id).table(self.bq_table_id)
        
        try:
            self.bigquery_client.get_table(table_ref)
            logger.info(f"📊 BigQuery table exists: {self.bq_table_id}")
        except Exception:
            schema = [
                bigquery.SchemaField("supplier_id", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("supplier_name", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("country", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("supplier_tier", "STRING", mode="NULLABLE"),
                bigquery.SchemaField("risk_score", "FLOAT", mode="REQUIRED"),
                bigquery.SchemaField("prediction_timestamp", "TIMESTAMP", mode="REQUIRED"),
                bigquery.SchemaField("model_version", "STRING", mode="REQUIRED"),
                bigquery.SchemaField("confidence_score", "FLOAT", mode="NULLABLE"),
                bigquery.SchemaField("feature_values", "JSON", mode="NULLABLE"),
                bigquery.SchemaField("weather_risk_data", "JSON", mode="NULLABLE"),
                bigquery.SchemaField("nlp_analysis", "JSON", mode="NULLABLE"),
                bigquery.SchemaField("genai_insights", "JSON", mode="NULLABLE"),
            ]
            
            table = bigquery.Table(table_ref, schema=schema)
            table = self.bigquery_client.create_table(table)
            logger.info(f"📊 Created BigQuery table: {self.bq_table_id}")
    
    def store_supplier_risk_data(self, risk_records: List[SupplierRiskRecord]) -> bool:
        """
        Store supplier risk data in cloud or local storage
        
        Args:
            risk_records: List of supplier risk records
            
        Returns:
            Success status
        """
        if self.use_local_fallback:
            return self._store_local_data(risk_records)
        else:
            return self._store_cloud_data(risk_records)
    
    def _store_cloud_data(self, risk_records: List[SupplierRiskRecord]) -> bool:
        """Store data in Google Cloud services"""
        try:
            logger.info(f"☁️ Storing {len(risk_records)} records to Google Cloud...")
            
            # Store in Cloud Storage (JSON files)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            blob_name = f"risk_predictions/batch_{timestamp}.json"
            blob = self.bucket.blob(blob_name)
            
            records_json = [asdict(record) for record in risk_records]
            blob.upload_from_string(json.dumps(records_json, indent=2))
            
            # Store in Firestore (NoSQL for real-time queries)
            for record in risk_records:
                doc_ref = self.firestore_client.collection(self.firestore_collection).document(record.supplier_id)
                doc_ref.set(asdict(record))
            
            # Store in BigQuery (Analytics and ML)
            table_ref = self.bigquery_client.dataset(self.bq_dataset_id).table(self.bq_table_id)
            
            # Prepare data for BigQuery
            bq_rows = []
            for record in risk_records:
                row = {
                    'supplier_id': record.supplier_id,
                    'supplier_name': record.supplier_name,
                    'country': record.country,
                    'supplier_tier': record.supplier_tier,
                    'risk_score': record.risk_score,
                    'prediction_timestamp': record.prediction_timestamp,
                    'model_version': record.model_version,
                    'confidence_score': record.confidence_score,
                    'feature_values': json.dumps(record.feature_values) if record.feature_values else None,
                    'weather_risk_data': json.dumps(record.weather_risk_data) if record.weather_risk_data else None,
                    'nlp_analysis': json.dumps(record.nlp_analysis) if record.nlp_analysis else None,
                    'genai_insights': json.dumps(record.genai_insights) if record.genai_insights else None,
                }
                bq_rows.append(row)
            
            errors = self.bigquery_client.insert_rows_json(table_ref, bq_rows)
            if errors:
                logger.error(f"❌ BigQuery insertion errors: {errors}")
                return False
            
            logger.info("✅ Data stored successfully in Google Cloud")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to store cloud data: {str(e)}")
            return False
    
    def _store_local_data(self, risk_records: List[SupplierRiskRecord]) -> bool:
        """Store data in local storage fallback"""
        try:
            logger.info(f"📁 Storing {len(risk_records)} records to local storage...")
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Store as JSON file
            json_file_path = f"{self.local_storage_path}/predictions/batch_{timestamp}.json"
            with open(json_file_path, 'w') as f:
                records_data = [asdict(record) for record in risk_records]
                json.dump(records_data, f, indent=2)
            
            # Store as CSV for easy analysis
            csv_file_path = f"{self.local_storage_path}/predictions/batch_{timestamp}.csv"
            df_data = []
            for record in risk_records:
                row = asdict(record)
                # Flatten nested dictionaries for CSV
                if record.weather_risk_data:
                    for k, v in record.weather_risk_data.items():
                        row[f'weather_{k}'] = v
                if record.nlp_analysis:
                    for k, v in record.nlp_analysis.items():
                        row[f'nlp_{k}'] = v
                df_data.append(row)
            
            df = pd.DataFrame(df_data)
            df.to_csv(csv_file_path, index=False)
            
            logger.info(f"✅ Data stored locally: {json_file_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to store local data: {str(e)}")
            return False
    
    def retrieve_supplier_data(self, supplier_id: Optional[str] = None, 
                             country: Optional[str] = None, 
                             time_range_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Retrieve supplier risk data from storage
        
        Args:
            supplier_id: Specific supplier ID (optional)
            country: Filter by country (optional)
            time_range_hours: Time range in hours for recent data
            
        Returns:
            List of supplier risk records
        """
        if self.use_local_fallback:
            return self._retrieve_local_data(supplier_id, country, time_range_hours)
        else:
            return self._retrieve_cloud_data(supplier_id, country, time_range_hours)
    
    def _retrieve_cloud_data(self, supplier_id: Optional[str], 
                           country: Optional[str], time_range_hours: int) -> List[Dict[str, Any]]:
        """Retrieve data from Google Cloud services"""
        try:
            logger.info("☁️ Retrieving data from Google Cloud...")
            
            # Query from Firestore for real-time data
            query = self.firestore_client.collection(self.firestore_collection)
            
            if supplier_id:
                doc_ref = self.firestore_client.collection(self.firestore_collection).document(supplier_id)
                doc = doc_ref.get()
                if doc.exists:
                    return [doc.to_dict()]
                else:
                    return []
            
            if country:
                query = query.where('country', '==', country)
            
            # Time range filter
            cutoff_time = datetime.now() - timedelta(hours=time_range_hours)
            query = query.where('prediction_timestamp', '>=', cutoff_time.isoformat())
            
            docs = query.stream()
            results = [doc.to_dict() for doc in docs]
            
            logger.info(f"✅ Retrieved {len(results)} records from Google Cloud")
            return results
            
        except Exception as e:
            logger.error(f"❌ Failed to retrieve cloud data: {str(e)}")
            return []
    
    def _retrieve_local_data(self, supplier_id: Optional[str], 
                           country: Optional[str], time_range_hours: int) -> List[Dict[str, Any]]:
        """Retrieve data from local storage"""
        try:
            logger.info("📁 Retrieving data from local storage...")
            
            results = []
            predictions_dir = f"{self.local_storage_path}/predictions"
            
            # Get recent JSON files
            cutoff_time = datetime.now() - timedelta(hours=time_range_hours)
            
            for filename in os.listdir(predictions_dir):
                if filename.endswith('.json') and filename.startswith('batch_'):
                    filepath = os.path.join(predictions_dir, filename)
                    
                    # Check file modification time
                    file_time = datetime.fromtimestamp(os.path.getmtime(filepath))
                    if file_time >= cutoff_time:
                        with open(filepath, 'r') as f:
                            batch_data = json.load(f)
                            
                            # Apply filters
                            for record in batch_data:
                                if supplier_id and record.get('supplier_id') != supplier_id:
                                    continue
                                if country and record.get('country') != country:
                                    continue
                                results.append(record)
            
            logger.info(f"✅ Retrieved {len(results)} records from local storage")
            return results
            
        except Exception as e:
            logger.error(f"❌ Failed to retrieve local data: {str(e)}")
            return []
    
    def get_analytics_summary(self) -> Dict[str, Any]:
        """
        Get analytics summary of stored risk data
        
        Returns:
            Analytics summary dictionary
        """
        if self.use_local_fallback:
            return self._get_local_analytics()
        else:
            return self._get_cloud_analytics()
    
    def _get_cloud_analytics(self) -> Dict[str, Any]:
        """Get analytics from BigQuery"""
        try:
            query = f"""
            SELECT 
                COUNT(*) as total_predictions,
                AVG(risk_score) as avg_risk_score,
                COUNT(DISTINCT supplier_id) as unique_suppliers,
                COUNT(DISTINCT country) as unique_countries,
                COUNTIF(risk_score >= 70) as high_risk_count,
                COUNTIF(risk_score BETWEEN 40 AND 69) as medium_risk_count,
                COUNTIF(risk_score < 40) as low_risk_count
            FROM `{self.project_id}.{self.bq_dataset_id}.{self.bq_table_id}`
            WHERE DATE(prediction_timestamp) >= DATE_SUB(CURRENT_DATE(), INTERVAL 7 DAY)
            """
            
            query_job = self.bigquery_client.query(query)
            results = list(query_job.result())
            
            if results:
                row = results[0]
                return {
                    'total_predictions': row.total_predictions,
                    'avg_risk_score': round(row.avg_risk_score, 2),
                    'unique_suppliers': row.unique_suppliers,
                    'unique_countries': row.unique_countries,
                    'risk_distribution': {
                        'high_risk': row.high_risk_count,
                        'medium_risk': row.medium_risk_count,
                        'low_risk': row.low_risk_count
                    }
                }
            else:
                return {'message': 'No data available'}
                
        except Exception as e:
            logger.error(f"❌ Failed to get cloud analytics: {str(e)}")
            return {'error': str(e)}
    
    def _get_local_analytics(self) -> Dict[str, Any]:
        """Get analytics from local storage"""
        try:
            all_data = self.retrieve_supplier_data(time_range_hours=24*7)  # Last 7 days
            
            if not all_data:
                return {'message': 'No data available'}
            
            df = pd.DataFrame(all_data)
            
            analytics = {
                'total_predictions': len(df),
                'avg_risk_score': round(df['risk_score'].mean(), 2),
                'unique_suppliers': df['supplier_id'].nunique(),
                'unique_countries': df['country'].nunique(),
                'risk_distribution': {
                    'high_risk': len(df[df['risk_score'] >= 70]),
                    'medium_risk': len(df[df['risk_score'].between(40, 69)]),
                    'low_risk': len(df[df['risk_score'] < 40])
                }
            }
            
            return analytics
            
        except Exception as e:
            logger.error(f"❌ Failed to get local analytics: {str(e)}")
            return {'error': str(e)}

# Example usage and testing
if __name__ == "__main__":
    # Initialize Vertex AI Data Manager
    data_manager = VertexAIDataManager()
    
    # Create sample risk records
    sample_records = [
        SupplierRiskRecord(
            supplier_id="SUP001",
            supplier_name="TechComponents Ltd",
            country="Germany",
            supplier_tier="Tier 1",
            risk_score=45.2,
            prediction_timestamp=datetime.now().isoformat(),
            model_version="v2.0",
            confidence_score=0.89,
            feature_values={'financial_health': 75, 'delivery_performance': 88},
            weather_risk_data={'overall_risk': 0.3},
            nlp_analysis={'sentiment': 'neutral'},
            genai_insights={'risk_level': 'medium'}
        ),
        SupplierRiskRecord(
            supplier_id="SUP002",
            supplier_name="GlobalMfg Corp",
            country="China",
            supplier_tier="Tier 2",
            risk_score=72.1,
            prediction_timestamp=datetime.now().isoformat(),
            model_version="v2.0",
            confidence_score=0.82,
            feature_values={'financial_health': 65, 'delivery_performance': 75},
            weather_risk_data={'overall_risk': 0.6},
            nlp_analysis={'sentiment': 'negative'},
            genai_insights={'risk_level': 'high'}
        )
    ]
    
    # Store data
    success = data_manager.store_supplier_risk_data(sample_records)
    print(f"📦 Data storage success: {success}")
    
    # Retrieve data
    retrieved_data = data_manager.retrieve_supplier_data()
    print(f"📊 Retrieved {len(retrieved_data)} records")
    
    # Get analytics
    analytics = data_manager.get_analytics_summary()
    print(f"📈 Analytics: {analytics}")