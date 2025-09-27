"""
BERT-based NLP Risk Assessment for Supply Chain Intelligence
"""

import os
import re
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
from datetime import datetime
from dataclasses import dataclass
import json

# Try to import transformers, use mock if not available for demo
try:
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, 
        pipeline, BertTokenizer, BertForSequenceClassification
    )
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers not available. Using synthetic NLP analysis.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class NLPRiskAnalysis:
    """NLP-based risk analysis results"""
    sentiment_score: float  # -1 (negative) to 1 (positive)
    risk_sentiment: str    # LOW, MEDIUM, HIGH
    key_topics: List[str]  # Identified risk topics
    confidence: float      # Model confidence (0-1)
    analysis_summary: str  # Human-readable summary

class SupplyChainNLPRiskAssessment:
    """
    Advanced NLP Risk Assessment using BERT and other transformers
    
    Analyzes news articles, incident reports, supplier communications,
    and market intelligence to assess supply chain risks through sentiment
    analysis and topic extraction.
    """
    
    def __init__(self, model_name: str = "bert-base-uncased"):
        """
        Initialize NLP Risk Assessment
        
        Args:
            model_name: Hugging Face model name for transformer
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu" if TRANSFORMERS_AVAILABLE else "cpu"
        
        if TRANSFORMERS_AVAILABLE:
            self._initialize_models()
        else:
            logger.warning("🤖 Transformers not available. Using synthetic NLP analysis for demo.")
            self.use_synthetic = True
    
    def _initialize_models(self):
        """Initialize BERT and other transformer models"""
        try:
            logger.info(f"🤖 Loading BERT model: {self.model_name}")
            
            # Sentiment analysis pipeline
            self.sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=0 if self.device == "cuda" else -1
            )
            
            # Named entity recognition for topics
            self.ner_pipeline = pipeline(
                "ner",
                model="dbmdz/bert-large-cased-finetuned-conll03-english",
                device=0 if self.device == "cuda" else -1,
                aggregation_strategy="simple"
            )
            
            # Text classification for risk categories
            self.risk_classifier = pipeline(
                "text-classification",
                model="nlptown/bert-base-multilingual-uncased-sentiment",
                device=0 if self.device == "cuda" else -1
            )
            
            self.use_synthetic = False
            logger.info("✅ BERT models loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load BERT models: {str(e)}")
            self.use_synthetic = True
    
    def analyze_text_risk(self, text: str, context: str = "general") -> NLPRiskAnalysis:
        """
        Analyze text for supply chain risk indicators
        
        Args:
            text: Text to analyze (news article, report, etc.)
            context: Context type (news, incident, supplier_comm, market)
            
        Returns:
            NLPRiskAnalysis object with results
        """
        if self.use_synthetic:
            return self._synthetic_nlp_analysis(text, context)
        
        try:
            # Clean and preprocess text
            cleaned_text = self._preprocess_text(text)
            
            # Sentiment analysis
            sentiment_result = self.sentiment_pipeline(cleaned_text)[0]
            sentiment_score = self._convert_sentiment_score(sentiment_result)
            
            # Extract key topics/entities
            entities = self.ner_pipeline(cleaned_text)
            key_topics = self._extract_risk_topics(entities, cleaned_text)
            
            # Risk classification
            risk_class = self.risk_classifier(cleaned_text)[0]
            confidence = risk_class['score']
            
            # Determine risk sentiment category
            risk_sentiment = self._categorize_risk_sentiment(sentiment_score)
            
            # Generate analysis summary
            analysis_summary = self._generate_analysis_summary(
                sentiment_score, key_topics, context, confidence
            )
            
            return NLPRiskAnalysis(
                sentiment_score=sentiment_score,
                risk_sentiment=risk_sentiment,
                key_topics=key_topics,
                confidence=confidence,
                analysis_summary=analysis_summary
            )
            
        except Exception as e:
            logger.error(f"❌ NLP analysis failed: {str(e)}")
            return self._synthetic_nlp_analysis(text, context)
    
    def _synthetic_nlp_analysis(self, text: str, context: str) -> NLPRiskAnalysis:
        """Generate synthetic NLP analysis for demo purposes"""
        
        # Simple keyword-based risk assessment
        risk_keywords = {
            'high_risk': ['disruption', 'shortage', 'delay', 'crisis', 'failure', 'bankruptcy', 
                         'strike', 'natural disaster', 'war', 'sanction', 'cyber attack'],
            'medium_risk': ['concern', 'issue', 'problem', 'challenge', 'volatility', 
                           'uncertainty', 'tension', 'inflation'],
            'positive': ['improvement', 'growth', 'success', 'expansion', 'partnership', 
                        'innovation', 'efficiency']
        }
        
        text_lower = text.lower()
        
        # Count risk indicators
        high_risk_count = sum(1 for word in risk_keywords['high_risk'] if word in text_lower)
        medium_risk_count = sum(1 for word in risk_keywords['medium_risk'] if word in text_lower)
        positive_count = sum(1 for word in risk_keywords['positive'] if word in text_lower)
        
        # Calculate sentiment score
        total_indicators = high_risk_count + medium_risk_count + positive_count
        if total_indicators == 0:
            sentiment_score = np.random.uniform(-0.1, 0.1)  # Neutral
        else:
            sentiment_score = (positive_count - high_risk_count * 2 - medium_risk_count) / (total_indicators + 1)
            sentiment_score = max(-1, min(1, sentiment_score))  # Clamp to [-1, 1]
        
        # Determine risk level
        if sentiment_score < -0.3:
            risk_sentiment = "HIGH"
        elif sentiment_score < 0.1:
            risk_sentiment = "MEDIUM"
        else:
            risk_sentiment = "LOW"
        
        # Extract key topics (simplified)
        key_topics = []
        for category, words in risk_keywords.items():
            found_words = [word for word in words if word in text_lower]
            key_topics.extend(found_words[:2])  # Limit to 2 per category
        
        key_topics = key_topics[:5]  # Limit total topics
        
        # Generate confidence (synthetic)
        confidence = np.random.uniform(0.7, 0.95)
        
        # Generate summary
        risk_level_desc = {
            "HIGH": "significant supply chain risks identified",
            "MEDIUM": "moderate risk factors present", 
            "LOW": "minimal risk indicators detected"
        }
        
        analysis_summary = f"NLP analysis indicates {risk_level_desc[risk_sentiment]}. "
        if key_topics:
            analysis_summary += f"Key risk factors: {', '.join(key_topics[:3])}."
        
        return NLPRiskAnalysis(
            sentiment_score=sentiment_score,
            risk_sentiment=risk_sentiment,
            key_topics=key_topics,
            confidence=confidence,
            analysis_summary=analysis_summary
        )
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess text for analysis"""
        # Remove extra whitespace and special characters
        text = re.sub(r'\s+', ' ', text.strip())
        text = re.sub(r'[^\w\s\.\,\!\?]', '', text)
        
        # Limit length for transformer models
        max_length = 512
        if len(text.split()) > max_length:
            text = ' '.join(text.split()[:max_length])
        
        return text
    
    def _convert_sentiment_score(self, sentiment_result: Dict) -> float:
        """Convert transformer sentiment to risk score"""
        label = sentiment_result['label'].upper()
        score = sentiment_result['score']
        
        # Convert to -1 to 1 scale (negative = high risk)
        if 'NEG' in label or 'NEGATIVE' in label:
            return -score
        elif 'POS' in label or 'POSITIVE' in label:
            return score
        else:  # Neutral
            return 0.0
    
    def _extract_risk_topics(self, entities: List[Dict], text: str) -> List[str]:
        """Extract supply chain risk topics from entities and text"""
        topics = []
        
        # Extract entity-based topics
        for entity in entities:
            if entity['score'] > 0.5:  # High confidence entities
                topics.append(entity['word'].replace('##', ''))
        
        # Add domain-specific risk topics
        supply_chain_topics = [
            'logistics', 'transportation', 'manufacturing', 'supplier',
            'inventory', 'production', 'distribution', 'warehouse',
            'shipping', 'customs', 'trade', 'raw materials'
        ]
        
        text_lower = text.lower()
        for topic in supply_chain_topics:
            if topic in text_lower and topic not in topics:
                topics.append(topic)
        
        return topics[:10]  # Limit to top 10 topics
    
    def _categorize_risk_sentiment(self, sentiment_score: float) -> str:
        """Categorize sentiment score into risk levels"""
        if sentiment_score < -0.3:
            return "HIGH"
        elif sentiment_score < 0.1:
            return "MEDIUM"
        else:
            return "LOW"
    
    def _generate_analysis_summary(self, sentiment_score: float, key_topics: List[str], 
                                 context: str, confidence: float) -> str:
        """Generate human-readable analysis summary"""
        risk_level = self._categorize_risk_sentiment(sentiment_score)
        
        summary_parts = []
        
        # Risk level description
        risk_descriptions = {
            "HIGH": "significant supply chain disruption risks detected",
            "MEDIUM": "moderate risk factors identified requiring monitoring",
            "LOW": "minimal risk indicators with stable outlook"
        }
        summary_parts.append(risk_descriptions[risk_level])
        
        # Context-specific insights
        context_insights = {
            "news": "Based on market news analysis",
            "incident": "From incident report analysis", 
            "supplier_comm": "Supplier communication indicates",
            "market": "Market intelligence suggests"
        }
        
        if context in context_insights:
            summary_parts.insert(0, context_insights[context])
        
        # Key topics
        if key_topics:
            summary_parts.append(f"Key factors: {', '.join(key_topics[:3])}")
        
        # Confidence indication
        if confidence > 0.8:
            summary_parts.append("(high confidence)")
        elif confidence > 0.6:
            summary_parts.append("(moderate confidence)")
        
        return ". ".join(summary_parts) + "."
    
    def analyze_supplier_news(self, supplier_name: str, country: str) -> NLPRiskAnalysis:
        """
        Analyze recent news for supplier-specific risks
        
        Args:
            supplier_name: Name of supplier
            country: Supplier country
            
        Returns:
            NLP risk analysis results
        """
        # In a real implementation, this would fetch news from APIs
        # For demo, we'll generate contextual synthetic news
        
        synthetic_news = self._generate_synthetic_news(supplier_name, country)
        return self.analyze_text_risk(synthetic_news, "news")
    
    def _generate_synthetic_news(self, supplier_name: str, country: str) -> str:
        """Generate synthetic news for demo purposes"""
        
        # Country-specific risk scenarios
        country_risks = {
            'China': "Trade tensions and supply chain diversification efforts continue to impact manufacturing sectors. Port congestion reported in major shipping hubs.",
            'Germany': "Energy costs remain elevated affecting manufacturing competitiveness. Strong industrial output maintains supply chain stability.",
            'Brazil': "Currency volatility and infrastructure challenges create logistics uncertainties. Agricultural exports show resilience.",
            'Japan': "Advanced manufacturing maintains high quality standards. Natural disaster preparedness strengthens supply chain resilience.",
            'India': "Rapid economic growth drives supply chain expansion. Infrastructure investments improve logistics capabilities.",
            'USA': "Domestic manufacturing initiatives reduce import dependencies. Labor market tightness affects production capacity.",
            'Mexico': "Strategic location benefits nearshoring trends. Cross-border trade flows remain strong.",
            'UK': "Post-Brexit trade arrangements create new logistics patterns. Financial services support supply chain financing.",
            'France': "European supply chain integration advances. Sustainability regulations influence sourcing decisions.",
            'Canada': "Natural resource availability supports manufacturing inputs. Cross-border trade relationships remain stable."
        }
        
        base_news = country_risks.get(country, "Market conditions show mixed signals with ongoing supply chain adaptations.")
        
        # Add supplier-specific context
        news_text = f"Recent developments affecting {supplier_name} operations in {country}: {base_news} Industry analysts continue monitoring regional supply chain dynamics and potential disruption factors."
        
        return news_text
    
    def batch_analyze_suppliers(self, supplier_df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform batch NLP risk analysis for multiple suppliers
        
        Args:
            supplier_df: DataFrame with supplier information
            
        Returns:
            Enhanced DataFrame with NLP risk features
        """
        logger.info("🤖 Starting NLP risk analysis for suppliers...")
        
        # Initialize new columns
        supplier_df['nlp_sentiment_score'] = 0.0
        supplier_df['nlp_risk_sentiment'] = "MEDIUM"
        supplier_df['nlp_key_topics'] = ""
        supplier_df['nlp_confidence'] = 0.0
        supplier_df['nlp_analysis_summary'] = ""
        
        # Process each supplier
        for idx, row in supplier_df.iterrows():
            supplier_name = row.get('supplier_name', f"Supplier_{idx}")
            country = row.get('country', 'Unknown')
            
            logger.info(f"🔍 Analyzing NLP risks for {supplier_name} ({country})")
            
            # Perform NLP analysis
            nlp_results = self.analyze_supplier_news(supplier_name, country)
            
            # Update DataFrame
            supplier_df.loc[idx, 'nlp_sentiment_score'] = nlp_results.sentiment_score
            supplier_df.loc[idx, 'nlp_risk_sentiment'] = nlp_results.risk_sentiment
            supplier_df.loc[idx, 'nlp_key_topics'] = ', '.join(nlp_results.key_topics)
            supplier_df.loc[idx, 'nlp_confidence'] = nlp_results.confidence
            supplier_df.loc[idx, 'nlp_analysis_summary'] = nlp_results.analysis_summary
        
        logger.info(f"✅ NLP analysis completed for {len(supplier_df)} suppliers")
        return supplier_df

# Example usage and testing
if __name__ == "__main__":
    # Initialize NLP risk assessment
    nlp_analyzer = SupplyChainNLPRiskAssessment()
    
    # Test with sample text
    sample_news = """
    Major shipping delays reported at key Asian ports due to typhoon disruption.
    Several automotive suppliers experiencing production shortages affecting
    global supply chains. Companies implementing contingency plans to minimize impact.
    """
    
    analysis = nlp_analyzer.analyze_text_risk(sample_news, "news")
    print(f"\n🤖 NLP Risk Analysis Results:")
    print(f"Sentiment Score: {analysis.sentiment_score:.3f}")
    print(f"Risk Level: {analysis.risk_sentiment}")
    print(f"Key Topics: {', '.join(analysis.key_topics)}")
    print(f"Summary: {analysis.analysis_summary}")
    
    # Test with sample supplier data
    sample_suppliers = pd.DataFrame({
        'supplier_id': [1, 2, 3],
        'supplier_name': ['TechComponents Ltd', 'GlobalMfg Corp', 'LocalSupply Inc'],
        'country': ['Germany', 'China', 'Brazil']
    })
    
    enhanced_suppliers = nlp_analyzer.batch_analyze_suppliers(sample_suppliers)
    print(f"\n🎯 Enhanced Supplier Data with NLP:")
    print(enhanced_suppliers[['supplier_name', 'country', 'nlp_risk_sentiment', 'nlp_analysis_summary']])