"""
NLP Pipeline for Supply Chain Risk Signal Extraction

This module implements natural language processing capabilities to extract risk signals
from unstructured text sources like news articles, social media posts, and reports.
"""

import re
import nltk
import numpy as np
import pandas as pd
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import requests
from bs4 import BeautifulSoup
import logging
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import json

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('vader_lexicon', quiet=True)
except:
    pass

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainNLP:
    """
    NLP pipeline for extracting supply chain risk signals from text data.
    
    Processes news articles, social media posts, and other unstructured text
    to identify and quantify supply chain disruption risks.
    """
    
    def __init__(self):
        """Initialize the NLP pipeline."""
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.is_fitted = False
        
        # Risk-related keywords and their weights
        self.risk_keywords = {
            'weather': {
                'typhoon': 0.9, 'hurricane': 0.9, 'cyclone': 0.9, 'storm': 0.7,
                'flood': 0.8, 'drought': 0.6, 'earthquake': 0.9, 'tsunami': 0.95,
                'volcano': 0.8, 'wildfire': 0.7, 'blizzard': 0.6, 'hail': 0.5
            },
            'geopolitical': {
                'war': 0.95, 'conflict': 0.8, 'sanctions': 0.85, 'embargo': 0.9,
                'tariff': 0.7, 'trade war': 0.85, 'political unrest': 0.8,
                'coup': 0.9, 'revolution': 0.85, 'protest': 0.6, 'strike': 0.7,
                'lockdown': 0.8, 'border closure': 0.8
            },
            'operational': {
                'fire': 0.8, 'explosion': 0.9, 'accident': 0.7, 'breakdown': 0.6,
                'maintenance': 0.4, 'closure': 0.7, 'shutdown': 0.8, 'delay': 0.6,
                'congestion': 0.7, 'bottleneck': 0.6, 'shortage': 0.8, 'outage': 0.7
            },
            'economic': {
                'inflation': 0.6, 'recession': 0.8, 'crisis': 0.8, 'bankruptcy': 0.9,
                'default': 0.85, 'currency devaluation': 0.7, 'market crash': 0.9,
                'financial crisis': 0.85, 'liquidity crisis': 0.8
            },
            'health': {
                'pandemic': 0.95, 'epidemic': 0.8, 'outbreak': 0.8, 'quarantine': 0.7,
                'health emergency': 0.8, 'disease': 0.6, 'contamination': 0.8
            },
            'cyber': {
                'cyber attack': 0.9, 'ransomware': 0.9, 'data breach': 0.7,
                'system failure': 0.8, 'network outage': 0.7, 'hacking': 0.8
            }
        }
        
        # Supply chain related terms for context filtering
        self.supply_chain_terms = {
            'shipping', 'logistics', 'supply chain', 'freight', 'cargo', 'port',
            'warehouse', 'distribution', 'transportation', 'delivery', 'import',
            'export', 'trade', 'manufacturing', 'factory', 'supplier', 'vendor',
            'container', 'vessel', 'truck', 'rail', 'air cargo', 'customs',
            'border', 'terminal', 'dock', 'inventory', 'procurement'
        }
        
        # Location patterns for geographic extraction
        self.location_patterns = [
            r'\b[A-Z][a-z]+ (?:Port|Harbor|Harbour)\b',
            r'\b(?:Port|Harbor|Harbour) of [A-Z][a-z]+\b',
            r'\b[A-Z][a-z]+(?:, [A-Z][a-z]+)?\b(?= port| airport| terminal)',
            r'\b(?:in|at|near) ([A-Z][a-z]+(?:, [A-Z][a-z]+)?)\b'
        ]
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text for analysis.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs, email addresses, and special characters
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def extract_keywords(self, text: str) -> Dict[str, List[Tuple[str, float]]]:
        """
        Extract risk-related keywords from text.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, List[Tuple[str, float]]]: Keywords by category with weights
        """
        text_lower = text.lower()
        found_keywords = {}
        
        for category, keywords in self.risk_keywords.items():
            category_keywords = []
            
            for keyword, weight in keywords.items():
                # Count occurrences (including partial matches for multi-word terms)
                if ' ' in keyword:
                    count = len(re.findall(rf'\b{re.escape(keyword)}\b', text_lower))
                else:
                    count = len(re.findall(rf'\b{re.escape(keyword)}\w*', text_lower))
                
                if count > 0:
                    # Adjust weight based on frequency (diminishing returns)
                    adjusted_weight = weight * min(count, 3) / 3.0
                    category_keywords.append((keyword, adjusted_weight))
            
            if category_keywords:
                found_keywords[category] = category_keywords
        
        return found_keywords
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment of text using multiple approaches.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            Dict[str, float]: Sentiment scores
        """
        # TextBlob sentiment
        blob = TextBlob(text)
        textblob_sentiment = blob.sentiment
        
        # VADER sentiment (better for social media)
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            analyzer = SentimentIntensityAnalyzer()
            vader_scores = analyzer.polarity_scores(text)
        except ImportError:
            vader_scores = {'compound': 0, 'pos': 0, 'neu': 0, 'neg': 0}
        
        return {
            'textblob_polarity': textblob_sentiment.polarity,
            'textblob_subjectivity': textblob_sentiment.subjectivity,
            'vader_compound': vader_scores['compound'],
            'vader_positive': vader_scores['pos'],
            'vader_negative': vader_scores['neg'],
            'vader_neutral': vader_scores['neu']
        }
    
    def extract_locations(self, text: str) -> List[str]:
        """
        Extract location mentions from text.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            List[str]: Extracted location names
        """
        locations = set()
        
        for pattern in self.location_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                location = match.group(0).strip()
                # Clean up the location name
                location = re.sub(r'\b(?:in|at|near)\s+', '', location, flags=re.IGNORECASE)
                locations.add(location)
        
        # Also look for capitalized words that might be places
        words = text.split()
        for i, word in enumerate(words):
            if word[0].isupper() and len(word) > 3:
                # Check if it's followed by supply chain related terms
                if i < len(words) - 1:
                    next_word = words[i + 1].lower()
                    if any(term in next_word for term in ['port', 'terminal', 'airport', 'factory']):
                        locations.add(word)
        
        return list(locations)
    
    def calculate_supply_chain_relevance(self, text: str) -> float:
        """
        Calculate how relevant the text is to supply chain operations.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            float: Relevance score (0-1)
        """
        text_lower = text.lower()
        
        # Count supply chain related terms
        term_count = 0
        total_words = len(text_lower.split())
        
        for term in self.supply_chain_terms:
            count = len(re.findall(rf'\b{re.escape(term)}\b', text_lower))
            term_count += count
        
        # Calculate relevance score
        if total_words == 0:
            return 0.0
        
        relevance = min(term_count / total_words * 10, 1.0)  # Scale and cap at 1.0
        return relevance
    
    def extract_dates(self, text: str) -> List[datetime]:
        """
        Extract dates from text.
        
        Args:
            text (str): Text to analyze
            
        Returns:
            List[datetime]: Extracted dates
        """
        dates = []
        
        # Common date patterns
        date_patterns = [
            r'\b\d{1,2}/\d{1,2}/\d{4}\b',  # MM/DD/YYYY or DD/MM/YYYY
            r'\b\d{4}-\d{1,2}-\d{1,2}\b',  # YYYY-MM-DD
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',
            r'\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{4}\b'
        ]
        
        for pattern in date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                date_str = match.group(0)
                try:
                    # Try to parse the date
                    parsed_date = pd.to_datetime(date_str, errors='coerce')
                    if parsed_date and not pd.isna(parsed_date):
                        dates.append(parsed_date)
                except:
                    continue
        
        return dates
    
    def process_text(self, text: str, source: str = 'unknown') -> Dict[str, Any]:
        """
        Process text and extract all relevant information.
        
        Args:
            text (str): Text to process
            source (str): Source of the text (news, twitter, etc.)
            
        Returns:
            Dict[str, Any]: Extracted information
        """
        # Preprocess text
        cleaned_text = self.preprocess_text(text)
        
        # Extract various features
        keywords = self.extract_keywords(text)
        sentiment = self.analyze_sentiment(text)
        locations = self.extract_locations(text)
        dates = self.extract_dates(text)
        relevance = self.calculate_supply_chain_relevance(text)
        
        # Calculate overall risk score
        risk_score = self.calculate_text_risk_score(keywords, sentiment, relevance)
        
        return {
            'original_text': text,
            'cleaned_text': cleaned_text,
            'source': source,
            'keywords': keywords,
            'sentiment': sentiment,
            'locations': locations,
            'dates': [d.isoformat() if hasattr(d, 'isoformat') else str(d) for d in dates],
            'supply_chain_relevance': relevance,
            'risk_score': risk_score,
            'processed_at': datetime.now().isoformat()
        }
    
    def calculate_text_risk_score(self, keywords: Dict, sentiment: Dict, relevance: float) -> float:
        """
        Calculate overall risk score from text analysis.
        
        Args:
            keywords (Dict): Extracted keywords by category
            sentiment (Dict): Sentiment analysis results
            relevance (float): Supply chain relevance score
            
        Returns:
            float: Overall risk score (0-1)
        """
        if not keywords or relevance < 0.1:
            return 0.0
        
        # Calculate keyword-based risk
        keyword_risk = 0.0
        total_weight = 0.0
        
        for category, category_keywords in keywords.items():
            category_weight = 0.0
            for keyword, weight in category_keywords:
                category_weight += weight
            
            # Normalize by category (cap at 1.0 per category)
            category_weight = min(category_weight, 1.0)
            keyword_risk += category_weight
            total_weight += 1.0
        
        if total_weight > 0:
            keyword_risk = keyword_risk / total_weight
        
        # Adjust based on sentiment (negative sentiment increases risk)
        sentiment_multiplier = 1.0
        if 'vader_compound' in sentiment:
            # More negative sentiment = higher risk
            sentiment_multiplier = 1.0 + (abs(min(sentiment['vader_compound'], 0)) * 0.3)
        
        # Combine scores
        final_risk = keyword_risk * sentiment_multiplier * relevance
        
        return min(final_risk, 1.0)
    
    def process_news_articles(self, articles: List[Dict]) -> pd.DataFrame:
        """
        Process a batch of news articles.
        
        Args:
            articles (List[Dict]): List of articles with 'title', 'content', 'url', etc.
            
        Returns:
            pd.DataFrame: Processed articles with risk signals
        """
        results = []
        
        for article in articles:
            # Combine title and content
            full_text = f"{article.get('title', '')} {article.get('content', '')}"
            
            # Process the text
            processed = self.process_text(full_text, source='news')
            
            # Add article metadata
            processed.update({
                'article_title': article.get('title', ''),
                'article_url': article.get('url', ''),
                'article_published': article.get('published_date', ''),
                'article_source': article.get('source', '')
            })
            
            results.append(processed)
        
        return pd.DataFrame(results)
    
    def generate_risk_alerts(self, processed_data: pd.DataFrame, risk_threshold: float = 0.6) -> List[Dict]:
        """
        Generate risk alerts based on processed text data.
        
        Args:
            processed_data (pd.DataFrame): Processed text data
            risk_threshold (float): Minimum risk score for alerts
            
        Returns:
            List[Dict]: Generated alerts
        """
        alerts = []
        
        high_risk_items = processed_data[processed_data['risk_score'] >= risk_threshold]
        
        for _, item in high_risk_items.iterrows():
            # Determine alert severity
            if item['risk_score'] >= 0.8:
                severity = 'Critical'
            elif item['risk_score'] >= 0.7:
                severity = 'High'
            else:
                severity = 'Medium'
            
            # Extract key risk factors
            risk_factors = []
            if isinstance(item['keywords'], dict):
                for category, keywords in item['keywords'].items():
                    if keywords:
                        risk_factors.extend([kw[0] for kw in keywords[:2]])  # Top 2 per category
            
            alert = {
                'alert_id': f"ALERT_{len(alerts):06d}",
                'severity': severity,
                'risk_score': item['risk_score'],
                'source': item['source'],
                'locations': item['locations'] if isinstance(item['locations'], list) else [],
                'risk_factors': risk_factors,
                'summary': item['original_text'][:200] + '...' if len(item['original_text']) > 200 else item['original_text'],
                'supply_chain_relevance': item['supply_chain_relevance'],
                'created_at': datetime.now().isoformat()
            }
            
            alerts.append(alert)
        
        return alerts


def create_sample_news_data() -> List[Dict]:
    """Create sample news articles for testing."""
    sample_articles = [
        {
            'title': 'Typhoon Disrupts Major Asian Shipping Routes',
            'content': 'A powerful typhoon has forced the closure of several major ports in Asia, including Shanghai and Hong Kong. Container ships are being redirected, causing significant delays in global supply chains. The storm is expected to impact trade volumes for the next week.',
            'url': 'https://example.com/typhoon-news',
            'source': 'Trade News',
            'published_date': '2025-09-25'
        },
        {
            'title': 'Factory Fire Halts Electronics Production',
            'content': 'A major electronics manufacturing facility in Taiwan has been shut down following a fire. The factory produces components for smartphones and computers. Supply chain disruptions are expected to affect technology companies worldwide.',
            'url': 'https://example.com/factory-fire',
            'source': 'Tech Weekly',
            'published_date': '2025-09-24'
        },
        {
            'title': 'Port Strike Threatens Holiday Shopping',
            'content': 'Dock workers at the Port of Los Angeles have gone on strike, demanding better working conditions. The strike could delay container shipments ahead of the holiday shopping season, potentially causing shortages of consumer goods.',
            'url': 'https://example.com/port-strike',
            'source': 'Logistics Today',
            'published_date': '2025-09-23'
        },
        {
            'title': 'New Trade Tariffs Announced',
            'content': 'The government has announced new tariffs on imported steel and aluminum, citing national security concerns. The tariffs are expected to increase costs for manufacturers and could lead to supply chain adjustments.',
            'url': 'https://example.com/trade-tariffs',
            'source': 'Economic Times',
            'published_date': '2025-09-22'
        }
    ]
    
    return sample_articles


if __name__ == "__main__":
    # Example usage
    nlp_processor = SupplyChainNLP()
    
    # Create sample data
    sample_articles = create_sample_news_data()
    
    # Process articles
    processed_data = nlp_processor.process_news_articles(sample_articles)
    
    # Generate alerts
    alerts = nlp_processor.generate_risk_alerts(processed_data)
    
    print(f"Processed {len(processed_data)} articles")
    print(f"Generated {len(alerts)} alerts")
    
    # Show sample results
    if len(alerts) > 0:
        print(f"\nSample Alert:")
        print(f"Severity: {alerts[0]['severity']}")
        print(f"Risk Score: {alerts[0]['risk_score']:.3f}")
        print(f"Summary: {alerts[0]['summary']}")