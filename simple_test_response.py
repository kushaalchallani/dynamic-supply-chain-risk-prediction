# Simple working response format
response_data = {
    'success': True,
    'supplier_info': {
        'name': 'Test Company',
        'id': 'TC001',
        'location': 'Test Location',
        'tier': 'Tier 1'
    },
    'risk_assessment': {
        'score': 50,
        'category': 'Medium',
        'level_description': 'This supplier presents medium risk level.',
        'key_factors': ['Test Factor 1', 'Test Factor 2']
    },
    'recommendations': [
        'Test recommendation 1',
        'Test recommendation 2'
    ],
    'action_plan': [
        {'action': 'Test action 1', 'timeline': '1 week'},
        {'action': 'Test action 2', 'timeline': '2 weeks'}
    ]
}