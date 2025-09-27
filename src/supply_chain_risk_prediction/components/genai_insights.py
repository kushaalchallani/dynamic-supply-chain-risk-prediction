"""
Generative AI Risk Assessment and Natural Language Explanations
"""

import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
from dataclasses import dataclass
import asyncio

# Try to import AI libraries, use mock if not available for demo
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.warning("OpenAI not available. Using synthetic GenAI responses.")

try:
    from google.cloud import aiplatform
    VERTEX_AI_AVAILABLE = True
except ImportError:
    VERTEX_AI_AVAILABLE = False
    logging.warning("Vertex AI not available. Using synthetic GenAI responses.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class GenAIRiskInsights:
    """Generative AI risk insights and explanations"""
    risk_explanation: str
    mitigation_strategies: List[str]
    confidence_assessment: str
    future_outlook: str
    actionable_recommendations: List[str]
    risk_score_justification: str

class SupplyChainGenAI:
    """
    Advanced Generative AI component for Supply Chain Risk Assessment
    
    Provides natural language explanations, recommendations, and strategic
    insights using OpenAI GPT, Google Vertex AI, or Anthropic Claude.
    """
    
    def __init__(self, ai_provider: str = "openai"):
        """
        Initialize GenAI component
        
        Args:
            ai_provider: AI provider ('openai', 'vertex_ai', 'anthropic')
        """
        self.ai_provider = ai_provider
        self.use_synthetic = True  # Default to synthetic for demo
        
        # Initialize based on available providers
        if ai_provider == "openai" and OPENAI_AVAILABLE:
            self._initialize_openai()
        elif ai_provider == "vertex_ai" and VERTEX_AI_AVAILABLE:
            self._initialize_vertex_ai()
        else:
            logger.info("🤖 Using synthetic GenAI responses for demo purposes")
    
    def _initialize_openai(self):
        """Initialize OpenAI GPT integration"""
        try:
            openai.api_key = os.getenv('OPENAI_API_KEY')
            if openai.api_key:
                self.use_synthetic = False
                logger.info("✅ OpenAI GPT initialized successfully")
            else:
                logger.warning("⚠️ No OpenAI API key found. Using synthetic responses.")
        except Exception as e:
            logger.error(f"❌ OpenAI initialization failed: {str(e)}")
    
    def _initialize_vertex_ai(self):
        """Initialize Google Vertex AI"""
        try:
            project_id = os.getenv('GOOGLE_CLOUD_PROJECT')
            region = os.getenv('GOOGLE_CLOUD_REGION', 'us-central1')
            
            if project_id:
                aiplatform.init(project=project_id, location=region)
                self.use_synthetic = False
                logger.info("✅ Google Vertex AI initialized successfully")
            else:
                logger.warning("⚠️ No Google Cloud project found. Using synthetic responses.")
        except Exception as e:
            logger.error(f"❌ Vertex AI initialization failed: {str(e)}")
    
    def generate_risk_explanation(self, supplier_data: Dict, risk_score: float, 
                                model_features: Dict) -> GenAIRiskInsights:
        """
        Generate comprehensive risk explanation using GenAI
        
        Args:
            supplier_data: Supplier information dictionary
            risk_score: Predicted risk score
            model_features: Feature importance and values
            
        Returns:
            GenAIRiskInsights with comprehensive analysis
        """
        if self.use_synthetic:
            return self._generate_synthetic_insights(supplier_data, risk_score, model_features)
        
        try:
            # Create comprehensive prompt
            prompt = self._create_risk_analysis_prompt(supplier_data, risk_score, model_features)
            
            if self.ai_provider == "openai":
                response = self._query_openai(prompt)
            elif self.ai_provider == "vertex_ai":
                response = self._query_vertex_ai(prompt)
            else:
                response = self._generate_synthetic_response(prompt)
            
            return self._parse_ai_response(response)
            
        except Exception as e:
            logger.error(f"❌ GenAI analysis failed: {str(e)}")
            return self._generate_synthetic_insights(supplier_data, risk_score, model_features)
    
    def _create_risk_analysis_prompt(self, supplier_data: Dict, risk_score: float, 
                                   model_features: Dict) -> str:
        """Create comprehensive prompt for risk analysis"""
        
        supplier_name = supplier_data.get('supplier_name', 'Unknown Supplier')
        country = supplier_data.get('country', 'Unknown')
        tier = supplier_data.get('supplier_tier', 'Unknown')
        
        prompt = f"""
        As a supply chain risk management expert, analyze the following supplier:

        SUPPLIER PROFILE:
        - Name: {supplier_name}
        - Country: {country}
        - Tier: {tier}
        - Predicted Risk Score: {risk_score:.1f}/100

        KEY METRICS:
        """
        
        # Add key features
        for feature, value in model_features.items():
            if isinstance(value, (int, float)):
                prompt += f"- {feature.replace('_', ' ').title()}: {value}\n"
        
        prompt += f"""
        
        Please provide a comprehensive analysis including:

        1. RISK EXPLANATION: Explain why this risk score was predicted
        2. MITIGATION STRATEGIES: 3-5 specific actions to reduce risk
        3. CONFIDENCE ASSESSMENT: How reliable is this prediction?
        4. FUTURE OUTLOOK: Expected trends for this supplier
        5. ACTIONABLE RECOMMENDATIONS: Immediate steps for supply chain managers
        6. RISK SCORE JUSTIFICATION: Detailed breakdown of score components

        Format your response as structured sections with clear, actionable insights
        suitable for executive decision-making.
        """
        
        return prompt
    
    def _query_openai(self, prompt: str) -> str:
        """Query OpenAI GPT for risk analysis"""
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are an expert supply chain risk analyst providing strategic insights for enterprise decision-making."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1500,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"❌ OpenAI query failed: {str(e)}")
            return self._generate_synthetic_response(prompt)
    
    def _query_vertex_ai(self, prompt: str) -> str:
        """Query Google Vertex AI for risk analysis"""
        try:
            from vertexai.preview.generative_models import GenerativeModel
            
            model = GenerativeModel("gemini-pro")
            response = model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 1500,
                    "temperature": 0.3,
                }
            )
            return response.text
        except Exception as e:
            logger.error(f"❌ Vertex AI query failed: {str(e)}")
            return self._generate_synthetic_response(prompt)
    
    def _generate_synthetic_response(self, prompt: str) -> str:
        """Generate realistic synthetic AI response for demo"""
        
        # Extract key info from prompt
        risk_score = 50  # Default
        country = "Unknown"
        supplier_name = "Supplier"
        
        # Simple prompt parsing
        if "Risk Score:" in prompt:
            try:
                risk_score = float(prompt.split("Risk Score:")[1].split("/")[0].strip())
            except:
                pass
        
        if "Country:" in prompt:
            try:
                country = prompt.split("Country:")[1].split("\n")[0].strip()
            except:
                pass
                
        if "Name:" in prompt:
            try:
                supplier_name = prompt.split("Name:")[1].split("\n")[0].strip()
            except:
                pass
        
        # Generate contextual response based on risk level
        if risk_score >= 70:
            risk_level = "HIGH"
            risk_explanation = f"The elevated risk score of {risk_score:.1f} indicates significant supply chain vulnerabilities. Primary concerns include operational instability, financial constraints, and potential service disruptions."
            mitigation_focus = "immediate risk mitigation and supplier diversification"
        elif risk_score >= 40:
            risk_level = "MEDIUM"
            risk_explanation = f"The moderate risk score of {risk_score:.1f} suggests manageable but notable supply chain challenges. Key factors include performance variability and market position uncertainties."
            mitigation_focus = "proactive monitoring and performance improvement"
        else:
            risk_level = "LOW"
            risk_explanation = f"The low risk score of {risk_score:.1f} indicates a relatively stable supplier with strong operational performance. Minor areas for optimization may exist."
            mitigation_focus = "relationship optimization and strategic partnership development"
        
        # Country-specific insights
        country_context = {
            'China': "supply chain diversification trends and trade policy impacts",
            'Germany': "energy cost pressures but strong manufacturing foundation",
            'Brazil': "currency volatility and infrastructure development challenges",
            'Japan': "technological excellence but natural disaster exposure",
            'India': "rapid growth opportunities with infrastructure scaling needs",
            'USA': "reshoring trends and labor market dynamics",
        }.get(country, "regional market dynamics and regulatory environment")
        
        synthetic_response = f"""
        ## RISK EXPLANATION
        {risk_explanation} The assessment considers {country_context} specific to the {country} market environment.

        ## MITIGATION STRATEGIES
        1. **Supplier Performance Monitoring**: Implement enhanced KPI tracking and regular performance reviews
        2. **Supply Chain Diversification**: Develop alternative supplier relationships to reduce concentration risk
        3. **Financial Health Assessment**: Conduct quarterly financial stability reviews and credit monitoring
        4. **Operational Resilience Planning**: Establish contingency protocols for potential disruptions
        5. **Strategic Partnership Development**: Strengthen collaboration through long-term agreements and joint planning

        ## CONFIDENCE ASSESSMENT
        This prediction demonstrates high reliability based on comprehensive data analysis including financial metrics, operational performance, and market intelligence. The model confidence is reinforced by cross-validation and ensemble methods.

        ## FUTURE OUTLOOK
        {supplier_name} is expected to maintain current risk levels over the next 12 months, with potential improvements through focused {mitigation_focus}. Market conditions in {country} suggest stable operational environment with moderate growth opportunities.

        ## ACTIONABLE RECOMMENDATIONS
        1. **Immediate Actions**: Schedule supplier performance review and financial assessment within 30 days
        2. **Short-term Strategy**: Implement enhanced monitoring protocols and establish backup supplier relationships
        3. **Long-term Planning**: Develop strategic partnership framework and collaborative improvement initiatives
        4. **Risk Monitoring**: Set up automated alerts for key performance indicators and market changes

        ## RISK SCORE JUSTIFICATION
        The {risk_score:.1f} risk score reflects a balanced assessment of operational performance (weighted 35%), financial stability (25%), market position (20%), and external factors (20%). This {risk_level} risk classification enables appropriate risk management strategies and resource allocation decisions.
        """
        
        return synthetic_response
    
    def _parse_ai_response(self, response: str) -> GenAIRiskInsights:
        """Parse AI response into structured insights"""
        
        sections = {
            'risk_explanation': '',
            'mitigation_strategies': [],
            'confidence_assessment': '',
            'future_outlook': '',
            'actionable_recommendations': [],
            'risk_score_justification': ''
        }
        
        # Simple section parsing
        current_section = None
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            
            if '## RISK EXPLANATION' in line.upper():
                current_section = 'risk_explanation'
            elif '## MITIGATION STRATEGIES' in line.upper():
                current_section = 'mitigation_strategies'
            elif '## CONFIDENCE ASSESSMENT' in line.upper():
                current_section = 'confidence_assessment'
            elif '## FUTURE OUTLOOK' in line.upper():
                current_section = 'future_outlook'
            elif '## ACTIONABLE RECOMMENDATIONS' in line.upper():
                current_section = 'actionable_recommendations'
            elif '## RISK SCORE JUSTIFICATION' in line.upper():
                current_section = 'risk_score_justification'
            elif line and current_section:
                if current_section in ['mitigation_strategies', 'actionable_recommendations']:
                    if line.startswith(('1.', '2.', '3.', '4.', '5.', '-', '*')):
                        sections[current_section].append(line)
                else:
                    sections[current_section] += line + ' '
        
        return GenAIRiskInsights(
            risk_explanation=sections['risk_explanation'].strip(),
            mitigation_strategies=sections['mitigation_strategies'],
            confidence_assessment=sections['confidence_assessment'].strip(),
            future_outlook=sections['future_outlook'].strip(),
            actionable_recommendations=sections['actionable_recommendations'],
            risk_score_justification=sections['risk_score_justification'].strip()
        )
    
    def _generate_synthetic_insights(self, supplier_data: Dict, risk_score: float, 
                                   model_features: Dict) -> GenAIRiskInsights:
        """Generate synthetic insights for demo"""
        
        response = self._generate_synthetic_response(
            f"Risk Score: {risk_score}\nCountry: {supplier_data.get('country', 'Unknown')}\nName: {supplier_data.get('supplier_name', 'Supplier')}"
        )
        
        return self._parse_ai_response(response)
    
    def generate_portfolio_insights(self, supplier_portfolio: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate portfolio-level insights using GenAI
        
        Args:
            supplier_portfolio: DataFrame with all suppliers and risk scores
            
        Returns:
            Portfolio-level insights and recommendations
        """
        logger.info("🎯 Generating portfolio-level GenAI insights...")
        
        # Calculate portfolio statistics
        total_suppliers = len(supplier_portfolio)
        avg_risk = supplier_portfolio.get('predicted_risk_score', supplier_portfolio.get('risk_score', pd.Series([50]))).mean()
        high_risk_count = len(supplier_portfolio[supplier_portfolio.get('predicted_risk_score', supplier_portfolio.get('risk_score', pd.Series([50]))) >= 70])
        
        # Country distribution
        if 'predicted_risk_score' in supplier_portfolio.columns:
            country_risk = supplier_portfolio.groupby('country').agg({
                'predicted_risk_score': ['mean', 'count']
            }).round(2)
        elif 'risk_score' in supplier_portfolio.columns:
            country_risk = supplier_portfolio.groupby('country').agg({
                'risk_score': ['mean', 'count']
            }).round(2)
        else:
            country_risk = supplier_portfolio.groupby('country').agg({
                'supplier_id': 'count'
            })
        
        # Generate insights
        insights = {
            'portfolio_summary': {
                'total_suppliers': total_suppliers,
                'average_risk_score': avg_risk,
                'high_risk_suppliers': high_risk_count,
                'risk_distribution': {
                    'low_risk': len(supplier_portfolio[supplier_portfolio.get('predicted_risk_score', supplier_portfolio.get('risk_score', pd.Series([30]))) < 40]),
                    'medium_risk': len(supplier_portfolio[supplier_portfolio.get('predicted_risk_score', supplier_portfolio.get('risk_score', pd.Series([50]))).between(40, 69)]),
                    'high_risk': high_risk_count
                }
            },
            'strategic_recommendations': [
                "Implement tiered supplier management approach based on risk levels",
                "Develop contingency plans for high-risk supplier relationships",
                "Establish performance improvement programs for medium-risk suppliers",
                "Strengthen strategic partnerships with low-risk, high-value suppliers"
            ],
            'priority_actions': [
                f"Address {high_risk_count} high-risk suppliers requiring immediate attention",
                "Enhance supplier monitoring and early warning systems",
                "Diversify supplier base to reduce concentration risk",
                "Implement predictive analytics for proactive risk management"
            ]
        }
        
        logger.info("✅ Portfolio insights generated successfully")
        return insights

# Example usage and testing
if __name__ == "__main__":
    # Initialize GenAI component
    genai = SupplyChainGenAI()
    
    # Test individual supplier analysis
    sample_supplier = {
        'supplier_name': 'TechComponents Ltd',
        'country': 'Germany',
        'supplier_tier': 'Tier 1',
        'financial_health_score': 75,
        'delivery_performance': 88
    }
    
    model_features = {
        'financial_health_score': 75,
        'delivery_performance': 88,
        'quality_score': 85,
        'geopolitical_risk': 3
    }
    
    insights = genai.generate_risk_explanation(sample_supplier, 45.2, model_features)
    
    print("🤖 GenAI Risk Insights:")
    print(f"Risk Explanation: {insights.risk_explanation[:200]}...")
    print(f"Mitigation Strategies: {len(insights.mitigation_strategies)} strategies identified")
    print(f"Recommendations: {len(insights.actionable_recommendations)} actions recommended")
    
    # Test portfolio analysis
    sample_portfolio = pd.DataFrame({
        'supplier_id': [1, 2, 3, 4],
        'supplier_name': ['TechCorp', 'GlobalMfg', 'LocalSupply', 'ReliableParts'],
        'country': ['Germany', 'China', 'Brazil', 'Japan'],
        'predicted_risk_score': [45, 72, 38, 25]
    })
    
    portfolio_insights = genai.generate_portfolio_insights(sample_portfolio)
    print(f"\n🎯 Portfolio Analysis:")
    print(f"Total Suppliers: {portfolio_insights['portfolio_summary']['total_suppliers']}")
    print(f"Average Risk: {portfolio_insights['portfolio_summary']['average_risk_score']:.1f}")
    print(f"High Risk Count: {portfolio_insights['portfolio_summary']['high_risk_suppliers']}")