#!/usr/bin/env python3
"""
Minimal working chatbot server to test the chat functionality
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return jsonify({'message': 'Minimal Chatbot Server', 'status': 'OK'})

@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'message': 'Minimal chatbot server is running',
        'status': 'healthy'
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    print("✅ CHAT ENDPOINT REACHED!")
    try:
        data = request.get_json()
        print(f"📥 Received data: {data}")
        
        if not data or 'message' not in data:
            return jsonify({
                'success': False,
                'error': 'No message provided'
            }), 400
        
        message = data['message'].strip()
        print(f"💬 Processing message: {message}")
        
        # Simple test response
        response = {
            'success': True,
            'analysis_type': 'supplier_analysis',
            'risk_score': 42.5,
            'risk_category': 'Medium',
            'response': f'✅ Successfully processed: {message}',
            'recommendations': [
                'Monitor supplier performance closely',
                'Implement quality control measures',
                'Diversify supplier base to reduce risk'
            ],
            'timeline': '2-3 weeks for implementation',
            'confidence': 0.87
        }
        
        print(f"📤 Sending response: {response}")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("🚀 Starting minimal chatbot server...")
    print("📍 Available at: http://localhost:5002")
    print("🏥 Health check: http://localhost:5002/api/health")
    print("💬 Chatbot UI: http://localhost:5002/chatbot")
    app.run(debug=True, host='0.0.0.0', port=5002)