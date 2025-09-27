#!/usr/bin/env python3
"""
Simple Flask test server to diagnose the chatbot issue
"""

import os
import sys
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return jsonify({'message': 'Simple Test Server Running', 'status': 'OK'})

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'message': 'Test server healthy', 'status': 'OK'})

@app.route('/api/test-chat', methods=['POST'])
def test_chat():
    try:
        data = request.get_json()
        print(f"Received data: {data}")
        
        if not data or 'message' not in data:
            return jsonify({
                'success': False,
                'error': 'No message provided'
            }), 400
        
        message = data['message']
        
        return jsonify({
            'success': True,
            'message': f'Echo: {message}',
            'received_data': data,
            'analysis': 'Simple test response - server is working!'
        })
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("Starting simple test server...")
    app.run(debug=True, host='0.0.0.0', port=5001)