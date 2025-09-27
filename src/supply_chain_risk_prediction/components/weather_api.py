"""
Google Cloud Weather API Integration for Real-time Supply Chain Risk Assessment
"""

import os
import json
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class WeatherRiskMetrics:
    """Weather-based risk metrics for supply chain assessment"""
    temperature_risk: float
    precipitation_risk: float  
    wind_risk: float
    storm_risk: float
    overall_weather_risk: float
    risk_explanation: str

class WeatherRiskAssessment:
    """
    Advanced Weather API Integration for Supply Chain Risk Analysis
    
    Uses Google Cloud Weather API to assess real-time weather risks
    for supplier locations and transportation routes.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Weather Risk Assessment
        
        Args:
            api_key: Google Cloud API key for weather services
        """
        self.api_key = api_key or os.getenv('GOOGLE_CLOUD_API_KEY')
        if not self.api_key:
            logger.warning("No Google Cloud API key provided. Using synthetic weather data.")
            self.use_synthetic = True
        else:
            self.use_synthetic = False
            
        # Risk thresholds for different weather conditions
        self.risk_thresholds = {
            'temperature': {'extreme_cold': -10, 'extreme_heat': 35},
            'precipitation': {'heavy_rain': 50, 'extreme_rain': 100},
            'wind': {'high_wind': 25, 'extreme_wind': 40},
            'storm': {'moderate': 0.3, 'severe': 0.7}
        }
    
    def get_weather_data(self, location: str, days_ahead: int = 7) -> Dict:
        """
        Get weather data from Google Cloud Weather API
        
        Args:
            location: Location string (city, country)
            days_ahead: Number of days to forecast
            
        Returns:
            Weather data dictionary
        """
        if self.use_synthetic:
            return self._generate_synthetic_weather(location, days_ahead)
        
        try:
            # Google Cloud Weather API endpoint
            url = "https://weather.googleapis.com/v1/forecast"
            
            params = {
                'key': self.api_key,
                'location': location,
                'days': days_ahead,
                'format': 'json'
            }
            
            response = requests.get(url, params=params, timeout=10)
            
            if response.status_code == 200:
                weather_data = response.json()
                logger.info(f"✅ Retrieved weather data for {location}")
                return weather_data
            else:
                logger.warning(f"⚠️ Weather API error for {location}: {response.status_code}")
                return self._generate_synthetic_weather(location, days_ahead)
                
        except Exception as e:
            logger.error(f"❌ Weather API request failed for {location}: {str(e)}")
            return self._generate_synthetic_weather(location, days_ahead)
    
    def _generate_synthetic_weather(self, location: str, days_ahead: int = 7) -> Dict:
        """
        Generate realistic synthetic weather data for demo purposes
        
        Args:
            location: Location string
            days_ahead: Number of days to forecast
            
        Returns:
            Synthetic weather data dictionary
        """
        # Country-based weather patterns
        weather_patterns = {
            'China': {'temp_base': 15, 'rain_prob': 0.3, 'wind_base': 15},
            'Germany': {'temp_base': 10, 'rain_prob': 0.4, 'wind_base': 12},
            'Brazil': {'temp_base': 25, 'rain_prob': 0.5, 'wind_base': 8},
            'Japan': {'temp_base': 18, 'rain_prob': 0.3, 'wind_base': 10},
            'USA': {'temp_base': 20, 'rain_prob': 0.25, 'wind_base': 14},
            'India': {'temp_base': 28, 'rain_prob': 0.4, 'wind_base': 12},
            'Mexico': {'temp_base': 22, 'rain_prob': 0.2, 'wind_base': 10},
            'UK': {'temp_base': 12, 'rain_prob': 0.5, 'wind_base': 16},
            'France': {'temp_base': 14, 'rain_prob': 0.35, 'wind_base': 11},
            'Canada': {'temp_base': 5, 'rain_prob': 0.3, 'wind_base': 13}
        }
        
        # Get country from location string
        country = location.split(',')[-1].strip() if ',' in location else location
        pattern = weather_patterns.get(country, weather_patterns['USA'])
        
        # Generate forecast data
        forecast_days = []
        for day in range(days_ahead):
            date = datetime.now() + timedelta(days=day)
            
            # Add some randomness to base patterns
            temp_variation = np.random.normal(0, 5)
            rain_chance = np.random.random()
            wind_variation = np.random.normal(0, 3)
            
            day_data = {
                'date': date.strftime('%Y-%m-%d'),
                'temperature': pattern['temp_base'] + temp_variation,
                'precipitation_mm': np.random.exponential(10) if rain_chance < pattern['rain_prob'] else 0,
                'wind_speed': max(0, pattern['wind_base'] + wind_variation),
                'storm_probability': np.random.random() * 0.3,
                'humidity': np.random.uniform(40, 80),
                'pressure': np.random.uniform(1000, 1020)
            }
            
            forecast_days.append(day_data)
        
        return {
            'location': location,
            'forecast': forecast_days,
            'generated_at': datetime.now().isoformat(),
            'source': 'synthetic'
        }
    
    def calculate_weather_risk(self, weather_data: Dict) -> WeatherRiskMetrics:
        """
        Calculate comprehensive weather risk metrics
        
        Args:
            weather_data: Weather data from API or synthetic
            
        Returns:
            WeatherRiskMetrics object with risk scores
        """
        forecast = weather_data.get('forecast', [])
        
        if not forecast:
            return WeatherRiskMetrics(0, 0, 0, 0, 0, "No weather data available")
        
        # Calculate individual risk components
        temperature_risks = []
        precipitation_risks = []
        wind_risks = []
        storm_risks = []
        
        for day in forecast:
            # Temperature risk (extreme cold or heat)
            temp = day.get('temperature', 20)
            temp_risk = 0
            if temp < self.risk_thresholds['temperature']['extreme_cold']:
                temp_risk = min(1.0, abs(temp - self.risk_thresholds['temperature']['extreme_cold']) / 20)
            elif temp > self.risk_thresholds['temperature']['extreme_heat']:
                temp_risk = min(1.0, (temp - self.risk_thresholds['temperature']['extreme_heat']) / 15)
            temperature_risks.append(temp_risk)
            
            # Precipitation risk
            precip = day.get('precipitation_mm', 0)
            if precip >= self.risk_thresholds['precipitation']['extreme_rain']:
                precip_risk = 1.0
            elif precip >= self.risk_thresholds['precipitation']['heavy_rain']:
                precip_risk = 0.7
            elif precip > 10:
                precip_risk = 0.3
            else:
                precip_risk = 0.0
            precipitation_risks.append(precip_risk)
            
            # Wind risk
            wind = day.get('wind_speed', 10)
            if wind >= self.risk_thresholds['wind']['extreme_wind']:
                wind_risk = 1.0
            elif wind >= self.risk_thresholds['wind']['high_wind']:
                wind_risk = 0.6
            elif wind > 20:
                wind_risk = 0.3
            else:
                wind_risk = 0.0
            wind_risks.append(wind_risk)
            
            # Storm risk
            storm_prob = day.get('storm_probability', 0)
            if storm_prob >= self.risk_thresholds['storm']['severe']:
                storm_risk = 1.0
            elif storm_prob >= self.risk_thresholds['storm']['moderate']:
                storm_risk = 0.5
            else:
                storm_risk = storm_prob
            storm_risks.append(storm_risk)
        
        # Average risks across forecast period
        avg_temp_risk = np.mean(temperature_risks)
        avg_precip_risk = np.mean(precipitation_risks)
        avg_wind_risk = np.mean(wind_risks)
        avg_storm_risk = np.mean(storm_risks)
        
        # Calculate overall risk (weighted combination)
        overall_risk = (
            avg_temp_risk * 0.25 +
            avg_precip_risk * 0.35 +
            avg_wind_risk * 0.25 +
            avg_storm_risk * 0.15
        )
        
        # Generate risk explanation
        risk_explanation = self._generate_risk_explanation(
            avg_temp_risk, avg_precip_risk, avg_wind_risk, avg_storm_risk
        )
        
        return WeatherRiskMetrics(
            temperature_risk=avg_temp_risk,
            precipitation_risk=avg_precip_risk,
            wind_risk=avg_wind_risk,
            storm_risk=avg_storm_risk,
            overall_weather_risk=overall_risk,
            risk_explanation=risk_explanation
        )
    
    def _generate_risk_explanation(self, temp_risk: float, precip_risk: float, 
                                 wind_risk: float, storm_risk: float) -> str:
        """Generate human-readable risk explanation"""
        explanations = []
        
        if temp_risk > 0.7:
            explanations.append("extreme temperature conditions")
        elif temp_risk > 0.3:
            explanations.append("moderate temperature concerns")
            
        if precip_risk > 0.7:
            explanations.append("heavy precipitation expected")
        elif precip_risk > 0.3:
            explanations.append("moderate rainfall risk")
            
        if wind_risk > 0.7:
            explanations.append("high wind speeds")
        elif wind_risk > 0.3:
            explanations.append("elevated wind conditions")
            
        if storm_risk > 0.7:
            explanations.append("severe storm probability")
        elif storm_risk > 0.3:
            explanations.append("potential storm activity")
        
        if not explanations:
            return "favorable weather conditions expected"
        
        return f"Risk factors: {', '.join(explanations)}"
    
    def enrich_supplier_data(self, supplier_df: pd.DataFrame) -> pd.DataFrame:
        """
        Enrich supplier dataframe with real-time weather risk data
        
        Args:
            supplier_df: DataFrame with supplier information including 'country' column
            
        Returns:
            Enhanced DataFrame with weather risk features
        """
        logger.info("🌤️ Starting weather risk enrichment...")
        
        # Initialize new columns
        supplier_df['weather_temperature_risk'] = 0.0
        supplier_df['weather_precipitation_risk'] = 0.0
        supplier_df['weather_wind_risk'] = 0.0
        supplier_df['weather_storm_risk'] = 0.0
        supplier_df['weather_overall_risk'] = 0.0
        supplier_df['weather_risk_explanation'] = ""
        
        # Process unique countries to avoid duplicate API calls
        unique_countries = supplier_df['country'].unique()
        country_weather_cache = {}
        
        for country in unique_countries:
            logger.info(f"🌍 Getting weather data for {country}...")
            weather_data = self.get_weather_data(country)
            weather_risk = self.calculate_weather_risk(weather_data)
            country_weather_cache[country] = weather_risk
        
        # Apply weather risk data to suppliers
        for idx, row in supplier_df.iterrows():
            country = row['country']
            if country in country_weather_cache:
                risk_metrics = country_weather_cache[country]
                
                supplier_df.loc[idx, 'weather_temperature_risk'] = risk_metrics.temperature_risk
                supplier_df.loc[idx, 'weather_precipitation_risk'] = risk_metrics.precipitation_risk
                supplier_df.loc[idx, 'weather_wind_risk'] = risk_metrics.wind_risk
                supplier_df.loc[idx, 'weather_storm_risk'] = risk_metrics.storm_risk
                supplier_df.loc[idx, 'weather_overall_risk'] = risk_metrics.overall_weather_risk
                supplier_df.loc[idx, 'weather_risk_explanation'] = risk_metrics.risk_explanation
        
        logger.info(f"✅ Weather enrichment completed for {len(supplier_df)} suppliers")
        return supplier_df

# Example usage and testing
if __name__ == "__main__":
    # Initialize weather assessment
    weather_api = WeatherRiskAssessment()
    
    # Test with sample supplier data
    sample_data = pd.DataFrame({
        'supplier_id': [1, 2, 3],
        'supplier_name': ['TechCorp', 'GlobalMfg', 'LocalSupply'],
        'country': ['Germany', 'China', 'Brazil']
    })
    
    # Enrich with weather data
    enriched_data = weather_api.enrich_supplier_data(sample_data)
    print("\n🌤️ Weather-Enhanced Supplier Data:")
    print(enriched_data[['supplier_name', 'country', 'weather_overall_risk', 'weather_risk_explanation']])