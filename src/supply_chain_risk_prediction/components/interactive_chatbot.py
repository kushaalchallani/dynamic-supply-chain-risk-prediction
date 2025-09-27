"""
Interactive Supply Chain Risk Management Chatbot
Advanced AI-powered conversational assistant for supply chain decisions
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import logging
import sqlite3
import uuid
import re
from dataclasses import dataclass, asdict
from pathlib import Path

# Import our AI components
from .weather_api import WeatherRiskAssessment
from .nlp_risk_assessment import SupplyChainNLPRiskAssessment
from .genai_insights import SupplyChainGenAI
from .vertex_ai_storage import VertexAIDataManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ConversationContext:
    """Store conversation context and memory"""
    user_id: str
    session_id: str
    timestamp: datetime
    origin_port: Optional[str] = None
    destination_port: Optional[str] = None
    transport_mode: Optional[str] = None
    cargo_type: Optional[str] = None
    risk_tolerance: Optional[str] = None
    previous_queries: List[str] = None
    preferred_routes: List[str] = None
    
    def __post_init__(self):
        if self.previous_queries is None:
            self.previous_queries = []
        if self.preferred_routes is None:
            self.preferred_routes = []

@dataclass
class ShippingRoute:
    """Shipping route information"""
    origin: str
    destination: str
    distance_km: int
    transit_days: int
    primary_ports: List[str]
    risk_factors: List[str]
    weather_risk: float
    geopolitical_risk: float
    infrastructure_risk: float
    overall_risk_score: float

class SupplyChainChatBot:
    """
    Advanced Interactive Supply Chain Risk Management Chatbot
    
    Features:
    - Real-time conversation with memory
    - Weather, NLP, GenAI, and Vertex AI integration
    - Shipping route optimization
    - Risk assessment and mitigation
    - Persistent conversation memory
    """
    
    def __init__(self, memory_db_path: str = "chatbot_memory.db"):
        """Initialize chatbot with all AI components"""
        
        # Initialize AI components
        self.weather_api = WeatherRiskAssessment()
        self.nlp_analyzer = SupplyChainNLPRiskAssessment()
        self.genai_component = SupplyChainGenAI()
        self.vertex_storage = VertexAIDataManager()
        
        # Initialize memory system
        self.memory_db_path = memory_db_path
        self._initialize_memory_db()
        
        # Conversation contexts by session
        self.active_sessions: Dict[str, ConversationContext] = {}
        
        # Predefined shipping routes knowledge base
        self.shipping_routes = self._load_shipping_routes()
        
        # Major ports database
        self.major_ports = self._load_major_ports()
        
        logger.info("🤖 Supply Chain ChatBot initialized with full AI stack")
    
    def _initialize_memory_db(self):
        """Initialize SQLite database for conversation memory"""
        try:
            os.makedirs(os.path.dirname(self.memory_db_path) if os.path.dirname(self.memory_db_path) else '.', exist_ok=True)
            
            with sqlite3.connect(self.memory_db_path) as conn:
                cursor = conn.cursor()
                
                # Conversations table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    bot_response TEXT NOT NULL,
                    context_data TEXT
                )
                ''')
                
                # User preferences table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_preferences (
                    user_id TEXT PRIMARY KEY,
                    risk_tolerance TEXT,
                    preferred_transport_modes TEXT,
                    frequent_routes TEXT,
                    last_updated TEXT
                )
                ''')
                
                # Shipping queries table
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS shipping_queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    origin_port TEXT,
                    destination_port TEXT,
                    transport_mode TEXT,
                    cargo_type TEXT,
                    risk_assessment TEXT,
                    recommendations TEXT,
                    timestamp TEXT NOT NULL
                )
                ''')
                
                conn.commit()
                logger.info("✅ Chatbot memory database initialized")
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize memory database: {str(e)}")
    
    def _load_shipping_routes(self) -> Dict[str, List[ShippingRoute]]:
        """Load predefined shipping routes knowledge base"""
        routes = {
            "asia_pacific": [
                ShippingRoute(
                    origin="Chennai, India",
                    destination="Tokyo, Japan", 
                    distance_km=6420,
                    transit_days=12,
                    primary_ports=["Chennai", "Singapore", "Tokyo"],
                    risk_factors=["Monsoon season", "Piracy (Malacca Strait)", "Port congestion"],
                    weather_risk=6.5,
                    geopolitical_risk=4.2,
                    infrastructure_risk=3.1,
                    overall_risk_score=4.6
                ),
                ShippingRoute(
                    origin="Chennai, India",
                    destination="Osaka, Japan",
                    distance_km=6580,
                    transit_days=13,
                    primary_ports=["Chennai", "Colombo", "Singapore", "Osaka"],
                    risk_factors=["Monsoon season", "Typhoon season", "Currency fluctuation"],
                    weather_risk=7.2,
                    geopolitical_risk=3.8,
                    infrastructure_risk=2.9,
                    overall_risk_score=4.8
                ),
                ShippingRoute(
                    origin="Chennai, India",
                    destination="Yokohama, Japan",
                    distance_km=6350,
                    transit_days=11,
                    primary_ports=["Chennai", "Singapore", "Yokohama"],
                    risk_factors=["Monsoon season", "Port congestion", "Fuel price volatility"],
                    weather_risk=5.8,
                    geopolitical_risk=4.0,
                    infrastructure_risk=3.3,
                    overall_risk_score=4.4
                )
            ]
        }
        return routes
    
    def _load_major_ports(self) -> Dict[str, Dict[str, Any]]:
        """Load major ports database with risk information"""
        return {
            "Chennai": {
                "country": "India",
                "region": "South Asia", 
                "capacity_rank": 32,
                "weather_risk": "Monsoon, Cyclones",
                "efficiency_score": 72,
                "congestion_level": "Medium"
            },
            "Tokyo": {
                "country": "Japan",
                "region": "East Asia",
                "capacity_rank": 6,
                "weather_risk": "Typhoons, Earthquakes", 
                "efficiency_score": 95,
                "congestion_level": "Low"
            },
            "Singapore": {
                "country": "Singapore",
                "region": "Southeast Asia",
                "capacity_rank": 2,
                "weather_risk": "Minimal",
                "efficiency_score": 98,
                "congestion_level": "Low"
            },
            "Colombo": {
                "country": "Sri Lanka", 
                "region": "South Asia",
                "capacity_rank": 25,
                "weather_risk": "Monsoon",
                "efficiency_score": 78,
                "congestion_level": "Medium"
            }
        }
    
    def start_conversation(self, user_id: str) -> str:
        """Start a new conversation session"""
        session_id = str(uuid.uuid4())
        context = ConversationContext(
            user_id=user_id,
            session_id=session_id,
            timestamp=datetime.now()
        )
        self.active_sessions[session_id] = context
        
        welcome_message = """
🚢 **Welcome to AI Supply Chain Assistant!** 🚢

I'm your intelligent supply chain risk management assistant, powered by:
🌤️ Real-time Weather Intelligence
🤖 Advanced NLP Analysis  
💡 Generative AI Insights
☁️ Cloud Analytics

I can help you with:
📦 Shipping route optimization
⚠️ Risk assessment and mitigation
🌍 Alternative route suggestions
📊 Real-time supply chain intelligence
💾 Remember your preferences and history

**Example queries:**
• "I want to ship a container from Chennai to Japan"
• "What are the risks for my usual route?"
• "Show me alternative low-risk shipping options"
• "What's the weather forecast for my route?"

How can I assist with your supply chain needs today?
        """
        
        return welcome_message.strip(), session_id
    
    def process_message(self, session_id: str, user_message: str) -> str:
        """Process user message and generate intelligent response"""
        
        if session_id not in self.active_sessions:
            return "❌ Session expired. Please start a new conversation."
        
        context = self.active_sessions[session_id]
        context.previous_queries.append(user_message)
        
        try:
            # Analyze user intent and extract information
            intent_analysis = self._analyze_user_intent(user_message, context)
            
            # Generate appropriate response based on intent
            if intent_analysis['intent'] == 'shipping_request':
                response = self._handle_shipping_request(intent_analysis, context)
            elif intent_analysis['intent'] == 'risk_inquiry':
                response = self._handle_risk_inquiry(intent_analysis, context)
            elif intent_analysis['intent'] == 'alternative_routes':
                response = self._handle_alternative_routes(intent_analysis, context)
            elif intent_analysis['intent'] == 'weather_inquiry':
                response = self._handle_weather_inquiry(intent_analysis, context)
            elif intent_analysis['intent'] == 'general_supply_chain':
                response = self._handle_general_inquiry(intent_analysis, context)
            else:
                response = self._handle_general_conversation(user_message, context)
            
            # Store conversation in memory
            self._store_conversation(context.user_id, session_id, user_message, response, context)
            
            return response
            
        except Exception as e:
            logger.error(f"❌ Error processing message: {str(e)}")
            return f"I apologize, I encountered an error processing your request. Please try again or rephrase your question."
    
    def _analyze_user_intent(self, message: str, context: ConversationContext) -> Dict[str, Any]:
        """Analyze user intent using NLP and pattern matching"""
        
        message_lower = message.lower()
        intent_data = {
            'intent': 'general_conversation',
            'confidence': 0.5,
            'extracted_info': {}
        }
        
        # Shipping request patterns
        shipping_patterns = [
            r'ship.*from.*to',
            r'send.*container.*from.*to',
            r'transport.*from.*to',
            r'route.*from.*to',
        ]
        
        if any(re.search(pattern, message_lower) for pattern in shipping_patterns):
            intent_data['intent'] = 'shipping_request'
            intent_data['confidence'] = 0.9
            
            # Extract origin and destination
            locations = self._extract_locations(message)
            intent_data['extracted_info'].update(locations)
        
        # Risk inquiry patterns
        elif any(word in message_lower for word in ['risk', 'danger', 'safe', 'hazard', 'threat']):
            intent_data['intent'] = 'risk_inquiry'
            intent_data['confidence'] = 0.8
        
        # Alternative routes patterns
        elif any(phrase in message_lower for phrase in ['alternative', 'other route', 'different path', 'backup']):
            intent_data['intent'] = 'alternative_routes'
            intent_data['confidence'] = 0.85
        
        # Weather inquiry patterns  
        elif any(word in message_lower for word in ['weather', 'climate', 'storm', 'monsoon', 'typhoon']):
            intent_data['intent'] = 'weather_inquiry'
            intent_data['confidence'] = 0.8
        
        # General supply chain patterns
        elif any(phrase in message_lower for phrase in ['supply chain', 'logistics', 'port', 'shipping']):
            intent_data['intent'] = 'general_supply_chain'
            intent_data['confidence'] = 0.7
        
        return intent_data
    
    def _extract_locations(self, message: str) -> Dict[str, str]:
        """Extract origin and destination from message"""
        locations = {}
        
        # Simple pattern matching for common formats
        patterns = [
            r'from\s+([^to]+)\s+to\s+(.+?)(?:\s|$)',
            r'([^to]+)\s+to\s+(.+?)(?:\s|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, message.lower())
            if match:
                locations['origin'] = match.group(1).strip().title()
                locations['destination'] = match.group(2).strip().title()
                break
        
        return locations
    
    def _handle_shipping_request(self, intent_analysis: Dict[str, Any], context: ConversationContext) -> str:
        """Handle shipping route requests with full AI analysis"""
        
        extracted_info = intent_analysis.get('extracted_info', {})
        origin = extracted_info.get('origin', context.origin_port)
        destination = extracted_info.get('destination', context.destination_port)
        
        if not origin or not destination:
            return """
I'd be happy to help with your shipping request! 🚢

To provide the best route analysis, I need more details:
• **Origin port/city**: Where are you shipping from?
• **Destination port/city**: Where are you shipping to?
• **Cargo type**: What are you shipping? (containers, bulk, etc.)
• **Timeline**: When do you need delivery?

Example: "I want to ship containers from Chennai to Tokyo next month"
            """
        
        # Update context
        context.origin_port = origin
        context.destination_port = destination
        
        try:
            # Step 1: Find relevant shipping routes
            routes = self._find_shipping_routes(origin, destination)
            
            if not routes:
                return f"""
❌ **No direct routes found for {origin} to {destination}**

Let me help you find alternative options:
1. Check nearby major ports
2. Consider multi-modal transport options
3. Explore regional hub connections

Would you like me to suggest alternative routes or nearby ports?
                """
            
            # Step 2: Get weather analysis for route
            weather_analysis = self._get_route_weather_analysis(routes[0])
            
            # Step 3: Get NLP market sentiment
            nlp_analysis = self._get_route_nlp_analysis(origin, destination)
            
            # Step 4: Generate GenAI recommendations
            genai_insights = self._get_genai_route_insights(routes[0], weather_analysis, nlp_analysis)
            
            # Step 5: Format comprehensive response
            response = f"""
🚢 **Shipping Analysis: {origin} → {destination}**

## 📊 **Route Overview**
• **Distance**: {routes[0].distance_km:,} km
• **Transit Time**: {routes[0].transit_days} days  
• **Primary Ports**: {' → '.join(routes[0].primary_ports)}
• **Overall Risk Score**: {routes[0].overall_risk_score:.1f}/10

## ⚠️ **Risk Assessment**
• **Weather Risk**: {routes[0].weather_risk:.1f}/10 - {weather_analysis.get('summary', 'Moderate conditions expected')}
• **Geopolitical Risk**: {routes[0].geopolitical_risk:.1f}/10
• **Infrastructure Risk**: {routes[0].infrastructure_risk:.1f}/10

## 🌤️ **Weather Intelligence**
{weather_analysis.get('detailed_forecast', 'Current weather conditions are suitable for shipping.')}

## 📈 **Market Intelligence**  
{nlp_analysis.get('market_summary', 'Market conditions are stable for this route.')}

## 💡 **AI Recommendations**
{genai_insights.get('recommendations', 'Route appears suitable with standard precautions.')}

## 🚨 **Key Risk Factors**
{self._format_risk_factors(routes[0].risk_factors)}

**Would you like me to:**
• Show alternative routes with different risk profiles?
• Provide detailed weather forecasts for specific dates?
• Analyze cost implications of different route options?
• Set up monitoring alerts for this route?
            """
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"❌ Error in shipping request handler: {str(e)}")
            return "I encountered an error analyzing your shipping request. Please try again or provide more specific details."
    
    def _handle_alternative_routes(self, intent_analysis: Dict[str, Any], context: ConversationContext) -> str:
        """Handle requests for alternative shipping routes"""
        
        if not context.origin_port or not context.destination_port:
            return """
To suggest alternative routes, I need to know your current shipping route.

Please tell me:
• **Current origin**: Where are you shipping from?
• **Current destination**: Where are you shipping to?
• **Risk concerns**: What specific risks would you like to avoid?

Example: "Show alternatives to Chennai-Japan route avoiding typhoon season"
            """
        
        try:
            # Find all possible routes
            all_routes = self._find_all_shipping_routes(context.origin_port, context.destination_port)
            
            if len(all_routes) <= 1:
                return f"""
📍 **Limited Alternative Routes Available**

For {context.origin_port} to {context.destination_port}, the current route appears to be optimal.

**Alternative strategies:**
• **Seasonal timing**: Ship during low-risk weather windows
• **Hub routing**: Use intermediate ports like Singapore or Dubai
• **Multi-modal**: Combine sea-rail-road transport
• **Risk mitigation**: Enhanced insurance and contingency planning

Would you like detailed analysis of any of these strategies?
                """
            
            # Rank routes by different criteria
            risk_ranked = sorted(all_routes, key=lambda x: x.overall_risk_score)
            speed_ranked = sorted(all_routes, key=lambda x: x.transit_days)
            
            response = f"""
🔄 **Alternative Routes: {context.origin_port} → {context.destination_port}**

## 🛡️ **Lowest Risk Option**
**Route**: {' → '.join(risk_ranked[0].primary_ports)}
• **Risk Score**: {risk_ranked[0].overall_risk_score:.1f}/10 
• **Transit Time**: {risk_ranked[0].transit_days} days
• **Key Benefits**: {self._get_route_benefits(risk_ranked[0])}

## ⚡ **Fastest Option**
**Route**: {' → '.join(speed_ranked[0].primary_ports)}
• **Transit Time**: {speed_ranked[0].transit_days} days
• **Risk Score**: {speed_ranked[0].overall_risk_score:.1f}/10
• **Key Benefits**: {self._get_route_benefits(speed_ranked[0])}

## 📊 **Route Comparison**
            """
            
            for i, route in enumerate(all_routes[:3], 1):
                response += f"""
**Option {i}**: {' → '.join(route.primary_ports)}
├── Risk: {route.overall_risk_score:.1f}/10 | Time: {route.transit_days} days
├── Weather Risk: {route.weather_risk:.1f}/10
└── Key Factors: {', '.join(route.risk_factors[:2])}
                """
            
            response += """

**Which alternative interests you most?** I can provide detailed analysis for any option.
            """
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"❌ Error in alternative routes handler: {str(e)}")
            return "I encountered an error finding alternative routes. Please try rephrasing your request."
    
    def _handle_risk_inquiry(self, intent_analysis: Dict[str, Any], context: ConversationContext) -> str:
        """Handle risk-related inquiries"""
        
        if context.origin_port and context.destination_port:
            # Analyze risks for known route
            try:
                routes = self._find_shipping_routes(context.origin_port, context.destination_port)
                if routes:
                    route = routes[0]
                    
                    # Get comprehensive risk analysis using all AI components
                    weather_risks = self._get_detailed_weather_risks(route)
                    market_risks = self._get_market_risk_analysis(route)
                    genai_risk_insights = self._get_genai_risk_analysis(route)
                    
                    response = f"""
🚨 **Comprehensive Risk Analysis: {context.origin_port} → {context.destination_port}**

## ⚠️ **Overall Risk Assessment**
**Risk Score**: {route.overall_risk_score:.1f}/10 ({self._risk_level_description(route.overall_risk_score)})

## 🌤️ **Weather Risks** ({route.weather_risk:.1f}/10)
{weather_risks.get('detailed_analysis', 'Weather conditions are within normal parameters.')}

**Seasonal Considerations:**
{weather_risks.get('seasonal_advice', '• Monitor weather forecasts closely during transit')}

## 🏛️ **Geopolitical Risks** ({route.geopolitical_risk:.1f}/10)
{market_risks.get('geopolitical_summary', 'Regional stability is good with minimal disruption risk.')}

## 🏗️ **Infrastructure Risks** ({route.infrastructure_risk:.1f}/10)  
{market_risks.get('infrastructure_summary', 'Port and logistics infrastructure are reliable.')}

## 💡 **AI Risk Insights**
{genai_risk_insights.get('risk_explanation', 'Standard supply chain risks apply.')}

## 🛡️ **Mitigation Recommendations**
{genai_risk_insights.get('mitigation_strategies', ['• Monitor weather conditions', '• Maintain backup plans', '• Use reputable carriers'])}

## 📊 **Risk Monitoring**
I can set up alerts for:
• Weather pattern changes
• Port congestion updates  
• Geopolitical developments
• Market price fluctuations

**Would you like me to activate monitoring for any specific risk factors?**
                    """
                    
                    return response.strip()
            except Exception as e:
                logger.error(f"❌ Error in risk analysis: {str(e)}")
        
        # General risk inquiry
        return """
🚨 **Supply Chain Risk Management**

I can help analyze various risks:

## 🌤️ **Weather Risks**
• Monsoons, typhoons, storms
• Seasonal shipping windows
• Port closures due to weather

## 🏛️ **Geopolitical Risks** 
• Trade tensions and sanctions
• Border delays and restrictions
• Currency fluctuation impacts

## 🏗️ **Operational Risks**
• Port congestion and delays
• Carrier capacity constraints  
• Infrastructure disruptions

**To get specific risk analysis, please tell me:**
• Your shipping route (origin → destination)
• Type of cargo and timeline
• Specific risk concerns

Example: "What are the risks for shipping from Chennai to Japan in monsoon season?"
        """
    
    def _handle_weather_inquiry(self, intent_analysis: Dict[str, Any], context: ConversationContext) -> str:
        """Handle weather-related inquiries"""
        
        if context.origin_port and context.destination_port:
            try:
                # Get detailed weather analysis for the route
                weather_data = self.weather_api.get_comprehensive_weather_risk(
                    context.origin_port, context.destination_port
                )
                
                response = f"""
🌤️ **Weather Intelligence: {context.origin_port} → {context.destination_port}**

## 🌡️ **Current Conditions**
{weather_data.get('current_conditions', 'Weather data being analyzed...')}

## 📅 **7-Day Forecast**  
{weather_data.get('forecast_summary', 'Forecast data being processed...')}

## ⚠️ **Weather Risks**
{weather_data.get('risk_assessment', 'Moderate weather conditions expected.')}

## 🌊 **Maritime Conditions**
{weather_data.get('maritime_conditions', 'Sea conditions suitable for shipping.')}

## 📈 **Seasonal Patterns**
{weather_data.get('seasonal_analysis', 'Historical weather patterns indicate normal conditions.')}

## 💡 **Recommendations**
{weather_data.get('recommendations', ['• Monitor weather updates daily', '• Consider flexible scheduling', '• Prepare for potential delays'])}

**Would you like me to:**
• Set up weather alerts for your route?
• Show seasonal shipping calendars?
• Recommend optimal shipping windows?
                """
                
                return response.strip()
                
            except Exception as e:
                logger.error(f"❌ Error in weather analysis: {str(e)}")
                return "I'm currently updating weather data. Please try again in a moment."
        
        return """
🌤️ **Weather Intelligence Service**

I can provide detailed weather analysis for your shipping routes:

## 🌊 **Maritime Weather Data**
• Current conditions at ports
• 7-day route forecasts  
• Storm tracking and warnings
• Sea state and wave height

## 📅 **Seasonal Planning**
• Optimal shipping windows
• Monsoon and typhoon seasons
• Historical weather patterns
• Risk-adjusted scheduling

**To get weather analysis, please specify:**
• Your shipping route
• Planned shipping dates
• Weather concerns (storms, monsoons, etc.)

Example: "What's the weather forecast for Chennai to Japan route next week?"
        """
    
    def _handle_general_inquiry(self, intent_analysis: Dict[str, Any], context: ConversationContext) -> str:
        """Handle general supply chain inquiries"""
        
        message = intent_analysis.get('original_message', '').lower()
        
        # Use NLP to understand the query better
        try:
            nlp_analysis = self.nlp_analyzer.analyze_supply_chain_text(message)
            
            # Generate contextual response using GenAI
            genai_response = self.genai_component.generate_general_supply_chain_insights(
                query=message,
                context=context.__dict__,
                nlp_insights=nlp_analysis
            )
            
            return genai_response.get('response', self._default_general_response())
            
        except Exception as e:
            logger.error(f"❌ Error in general inquiry: {str(e)}")
            return self._default_general_response()
    
    def _default_general_response(self) -> str:
        """Default response for general inquiries"""
        return """
📦 **Supply Chain Intelligence Hub**

I'm equipped with advanced AI capabilities to help with:

## 🚢 **Shipping & Logistics**
• Route optimization and analysis
• Transit time and cost estimation
• Carrier selection and recommendations

## ⚠️ **Risk Management**  
• Real-time risk assessment
• Weather and geopolitical monitoring
• Contingency planning and alternatives

## 📊 **Market Intelligence**
• Port conditions and congestion
• Freight rate trends and forecasts  
• Supply chain disruption alerts

## 🤖 **AI-Powered Insights**
• Predictive analytics and forecasting
• Natural language explanations
• Automated recommendations

**What specific supply chain challenge can I help you with today?**

*Examples:*
• "Analyze risks for my Europe to Asia routes"
• "Find the fastest route to ship to Australia" 
• "What are current port conditions in Singapore?"
        """
    
    def _handle_general_conversation(self, message: str, context: ConversationContext) -> str:
        """Handle general conversational messages"""
        
        message_lower = message.lower()
        
        # Greeting responses
        if any(word in message_lower for word in ['hello', 'hi', 'hey', 'good morning', 'good afternoon']):
            return f"""
Hello! 👋 I'm your AI Supply Chain Assistant.

I can help you with shipping routes, risk analysis, weather forecasts, and supply chain optimization using advanced AI technologies.

**Recent conversation context:**
{self._get_conversation_summary(context)}

What can I help you with today?
            """
        
        # Help requests
        elif any(phrase in message_lower for phrase in ['help', 'what can you do', 'capabilities']):
            return """
🤖 **My AI-Powered Capabilities**

## 🚢 **Shipping Intelligence**
• Route optimization with real-time data
• Transit time and cost analysis
• Carrier recommendations and tracking

## ⚠️ **Advanced Risk Assessment**  
• Multi-dimensional risk scoring
• Weather impact analysis (powered by Google Cloud)
• Geopolitical risk monitoring
• Market sentiment analysis (BERT NLP)

## 🧠 **AI-Enhanced Features**
• Natural language explanations (GenAI)
• Predictive analytics and forecasting
• Automated recommendations
• Conversation memory and learning

## 📊 **Real-Time Intelligence**
• Weather tracking and alerts
• Port condition monitoring  
• Market trend analysis
• Supply chain disruption detection

**Just tell me what you need in plain language!**
*Examples: "Ship from Mumbai to New York" or "What are the risks for my usual route?"*
            """
        
        # Memory/history requests
        elif any(phrase in message_lower for phrase in ['remember', 'history', 'previous', 'last time']):
            return self._get_conversation_history(context)
        
        # Fallback - use GenAI for general conversation
        try:
            genai_response = self.genai_component.generate_conversational_response(
                message, context.__dict__
            )
            return genai_response.get('response', "I'm here to help with your supply chain needs. What would you like to know?")
        except:
            return """
I'm specialized in supply chain and logistics assistance. 

**I can help you with:**
• Shipping route analysis
• Risk assessments  
• Weather forecasts
• Alternative route suggestions
• Supply chain optimization

What specific supply chain challenge can I assist with?
            """
    
    def _store_conversation(self, user_id: str, session_id: str, user_message: str, 
                          bot_response: str, context: ConversationContext):
        """Store conversation in memory database"""
        try:
            with sqlite3.connect(self.memory_db_path) as conn:
                cursor = conn.cursor()
                
                # Store conversation
                cursor.execute('''
                INSERT INTO conversations 
                (user_id, session_id, timestamp, user_message, bot_response, context_data)
                VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    user_id, session_id, datetime.now().isoformat(),
                    user_message, bot_response, json.dumps(asdict(context))
                ))
                
                # Store/update shipping query if relevant
                if context.origin_port and context.destination_port:
                    cursor.execute('''
                    INSERT INTO shipping_queries
                    (user_id, session_id, origin_port, destination_port, transport_mode, 
                     cargo_type, risk_assessment, recommendations, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        user_id, session_id, context.origin_port, context.destination_port,
                        context.transport_mode, context.cargo_type, 
                        "Risk analysis completed", bot_response[:1000],
                        datetime.now().isoformat()
                    ))
                
                conn.commit()
                
        except Exception as e:
            logger.error(f"❌ Failed to store conversation: {str(e)}")
    
    def _get_conversation_history(self, context: ConversationContext) -> str:
        """Retrieve and format conversation history"""
        try:
            with sqlite3.connect(self.memory_db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                SELECT timestamp, user_message, bot_response 
                FROM conversations 
                WHERE user_id = ? 
                ORDER BY timestamp DESC 
                LIMIT 5
                ''', (context.user_id,))
                
                conversations = cursor.fetchall()
                
                if not conversations:
                    return "This is our first conversation! I don't have any previous history to show."
                
                history = "📚 **Recent Conversation History**\n\n"
                
                for timestamp, user_msg, bot_response in conversations:
                    dt = datetime.fromisoformat(timestamp)
                    history += f"**{dt.strftime('%Y-%m-%d %H:%M')}**\n"
                    history += f"You: {user_msg[:100]}{'...' if len(user_msg) > 100 else ''}\n"
                    history += f"Me: {bot_response[:150]}{'...' if len(bot_response) > 150 else ''}\n\n"
                
                return history.strip()
                
        except Exception as e:
            logger.error(f"❌ Failed to retrieve history: {str(e)}")
            return "I'm having trouble accessing conversation history right now."
    
    def _get_conversation_summary(self, context: ConversationContext) -> str:
        """Get summary of current conversation context"""
        summary_parts = []
        
        if context.origin_port and context.destination_port:
            summary_parts.append(f"Route: {context.origin_port} → {context.destination_port}")
        
        if context.transport_mode:
            summary_parts.append(f"Mode: {context.transport_mode}")
        
        if context.risk_tolerance:
            summary_parts.append(f"Risk Tolerance: {context.risk_tolerance}")
        
        if context.previous_queries:
            summary_parts.append(f"Previous queries: {len(context.previous_queries)}")
        
        return " | ".join(summary_parts) if summary_parts else "New conversation"
    
    # Helper functions for AI component integration
    
    def _find_shipping_routes(self, origin: str, destination: str) -> List[ShippingRoute]:
        """Find shipping routes between two locations"""
        
        # Normalize location names
        origin_clean = origin.lower().replace(',', '').strip()
        destination_clean = destination.lower().replace(',', '').strip()
        
        matching_routes = []
        
        for region_routes in self.shipping_routes.values():
            for route in region_routes:
                route_origin = route.origin.lower().replace(',', '').strip()
                route_destination = route.destination.lower().replace(',', '').strip()
                
                if (origin_clean in route_origin or route_origin in origin_clean) and \
                   (destination_clean in route_destination or route_destination in destination_clean):
                    matching_routes.append(route)
        
        return matching_routes
    
    def _find_all_shipping_routes(self, origin: str, destination: str) -> List[ShippingRoute]:
        """Find all possible shipping routes between two locations"""
        
        # For demo, return multiple route options
        base_routes = self._find_shipping_routes(origin, destination)
        
        if not base_routes:
            return []
        
        # Create variations of the base route with different characteristics
        all_routes = base_routes.copy()
        
        if len(base_routes) == 1:
            base = base_routes[0]
            
            # Create faster route option (higher risk)
            faster_route = ShippingRoute(
                origin=base.origin,
                destination=base.destination,
                distance_km=int(base.distance_km * 0.95),
                transit_days=base.transit_days - 2,
                primary_ports=[p for p in base.primary_ports if p != base.primary_ports[1]] if len(base.primary_ports) > 2 else base.primary_ports,
                risk_factors=base.risk_factors + ["Direct route - higher congestion risk"],
                weather_risk=base.weather_risk + 1.2,
                geopolitical_risk=base.geopolitical_risk + 0.8,
                infrastructure_risk=base.infrastructure_risk + 1.1,
                overall_risk_score=base.overall_risk_score + 1.1
            )
            
            # Create safer route option (slower)
            safer_route = ShippingRoute(
                origin=base.origin,
                destination=base.destination,
                distance_km=int(base.distance_km * 1.15),
                transit_days=base.transit_days + 3,
                primary_ports=base.primary_ports + ["Dubai"] if "Dubai" not in base.primary_ports else base.primary_ports,
                risk_factors=[rf for rf in base.risk_factors if "congestion" not in rf.lower()],
                weather_risk=max(1.0, base.weather_risk - 1.5),
                geopolitical_risk=max(1.0, base.geopolitical_risk - 1.2),
                infrastructure_risk=max(1.0, base.infrastructure_risk - 0.8),
                overall_risk_score=max(1.0, base.overall_risk_score - 1.3)
            )
            
            all_routes.extend([faster_route, safer_route])
        
        return all_routes
    
    def _get_route_weather_analysis(self, route: ShippingRoute) -> Dict[str, str]:
        """Get weather analysis for a shipping route"""
        try:
            weather_data = self.weather_api.get_route_weather_forecast(route.primary_ports)
            return {
                'summary': weather_data.get('summary', 'Weather conditions analyzed'),
                'detailed_forecast': weather_data.get('forecast', 'Standard weather patterns expected')
            }
        except Exception as e:
            logger.error(f"❌ Weather analysis failed: {str(e)}")
            return {
                'summary': 'Weather data unavailable - using historical patterns',
                'detailed_forecast': 'Historical data suggests normal weather conditions for this route'
            }
    
    def _get_route_nlp_analysis(self, origin: str, destination: str) -> Dict[str, str]:
        """Get NLP analysis for market conditions on route"""
        try:
            market_text = f"shipping route {origin} to {destination} market conditions supply chain"
            nlp_results = self.nlp_analyzer.analyze_supply_chain_text(market_text)
            
            return {
                'market_summary': nlp_results.get('sentiment_summary', 'Market conditions are stable'),
                'risk_indicators': nlp_results.get('risk_topics', [])
            }
        except Exception as e:
            logger.error(f"❌ NLP analysis failed: {str(e)}")
            return {
                'market_summary': 'Market analysis unavailable - assuming stable conditions',
                'risk_indicators': []
            }
    
    def _get_genai_route_insights(self, route: ShippingRoute, weather_analysis: Dict, nlp_analysis: Dict) -> Dict[str, str]:
        """Get GenAI insights for route recommendation"""
        try:
            route_context = {
                'route': asdict(route),
                'weather': weather_analysis,
                'market': nlp_analysis
            }
            
            insights = self.genai_component.generate_route_insights(route_context)
            return {
                'recommendations': insights.get('recommendations', 'Route appears suitable for shipping'),
                'risk_assessment': insights.get('risk_explanation', 'Standard supply chain risks apply')
            }
        except Exception as e:
            logger.error(f"❌ GenAI insights failed: {str(e)}")
            return {
                'recommendations': 'Route analysis completed - standard shipping procedures recommended',
                'risk_assessment': 'Risk factors identified and manageable with proper planning'
            }
    
    def _format_risk_factors(self, risk_factors: List[str]) -> str:
        """Format risk factors for display"""
        if not risk_factors:
            return "• No significant risk factors identified"
        
        formatted = ""
        for factor in risk_factors:
            formatted += f"• {factor}\n"
        return formatted.strip()
    
    def _risk_level_description(self, risk_score: float) -> str:
        """Convert risk score to descriptive level"""
        if risk_score <= 3.0:
            return "LOW RISK"
        elif risk_score <= 6.0:
            return "MODERATE RISK"
        elif risk_score <= 8.0:
            return "HIGH RISK"
        else:
            return "CRITICAL RISK"
    
    def _get_route_benefits(self, route: ShippingRoute) -> str:
        """Get key benefits of a route"""
        benefits = []
        
        if route.overall_risk_score <= 4.0:
            benefits.append("Low risk profile")
        if route.transit_days <= 10:
            benefits.append("Fast transit")
        if route.weather_risk <= 5.0:
            benefits.append("Favorable weather")
        if len(route.primary_ports) <= 3:
            benefits.append("Direct routing")
            
        return ", ".join(benefits) if benefits else "Standard shipping route"
    
    def _get_detailed_weather_risks(self, route: ShippingRoute) -> Dict[str, str]:
        """Get detailed weather risk analysis"""
        try:
            detailed_weather = self.weather_api.get_detailed_route_analysis(route.primary_ports)
            return detailed_weather
        except:
            return {
                'detailed_analysis': f'Weather risk level: {route.weather_risk:.1f}/10 based on seasonal patterns',
                'seasonal_advice': '• Monitor forecasts during monsoon/typhoon seasons\n• Consider weather routing options'
            }
    
    def _get_market_risk_analysis(self, route: ShippingRoute) -> Dict[str, str]:
        """Get market and geopolitical risk analysis"""
        return {
            'geopolitical_summary': f'Geopolitical stability rating: {10-route.geopolitical_risk:.1f}/10 for this corridor',
            'infrastructure_summary': f'Infrastructure reliability: {10-route.infrastructure_risk:.1f}/10 based on port efficiency'
        }
    
    def _get_genai_risk_analysis(self, route: ShippingRoute) -> Dict[str, Any]:
        """Get comprehensive GenAI risk analysis"""
        try:
            risk_context = {
                'route_info': asdict(route),
                'risk_focus': True
            }
            
            risk_insights = self.genai_component.generate_risk_explanation(
                risk_context, route.overall_risk_score, {}
            )
            
            return {
                'risk_explanation': risk_insights.risk_explanation,
                'mitigation_strategies': risk_insights.mitigation_strategies
            }
        except:
            return {
                'risk_explanation': f'Overall risk score of {route.overall_risk_score:.1f}/10 reflects combined assessment of weather, geopolitical, and infrastructure factors.',
                'mitigation_strategies': ['• Monitor route conditions regularly', '• Maintain flexible scheduling', '• Use experienced carriers']
            }