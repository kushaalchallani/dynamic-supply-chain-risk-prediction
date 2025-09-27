"""
Working chat endpoint replacement for web_app.py
"""

@app.route('/api/chat', methods=['POST'])
def chat_analyze():
    """
    Fixed endpoint with correct response format for JavaScript frontend
    """
    try:
        print("🚀 CHAT ENDPOINT REACHED!")
        
        data = request.get_json()
        print(f"📥 Received data: {data}")
        
        if not data or 'message' not in data:
            return jsonify({
                'success': False,
                'error': 'No message provided'
            }), 400
        
        message = data['message'].strip()
        print(f"💬 Processing message: {message}")
        
        # Response format that matches JavaScript expectations
        response_data = {
            'success': True,
            'supplier_info': {
                'name': 'Test Company',
                'id': 'TC001', 
                'location': 'Test Location',
                'tier': 'Tier 1'
            },
            'risk_assessment': {
                'score': 65,
                'category': 'Medium',
                'level_description': f'Analysis for: {message}',
                'key_factors': ['Factor 1', 'Factor 2']
            },
            'recommendations': [
                'Recommendation 1: Monitor regularly',
                'Recommendation 2: Diversify suppliers'
            ],
            'action_plan': [
                {'action': 'Audit supplier', 'timeline': '1-2 weeks'},
                {'action': 'Review contracts', 'timeline': '2-3 weeks'}
            ]
        }
        
        print(f"✅ Sending response: {response_data}")
        return jsonify(response_data)
        
    except Exception as e:
        print(f"❌ Chat error: {str(e)}")
        import traceback
        print(f"❌ Traceback: {traceback.format_exc()}")
        return jsonify({
            'success': False,
            'error': f'Server error: {str(e)}'
        }), 500