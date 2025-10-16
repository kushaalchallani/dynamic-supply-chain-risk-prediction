"""
Test script for city abbreviations and same origin/destination validation
"""

# Test cases for abbreviations
test_cases = [
    # Abbreviation tests
    ("from LA to NYC", "Los Angeles to New York"),
    ("from LV to SF", "Las Vegas to San Francisco"),
    ("from la to nyc", "Los Angeles to New York"),
    ("from phx to sea", "Phoenix to Seattle"),
    ("from chi to dal", "Chicago to Dallas"),
    ("from hk to sg", "Hong Kong to Singapore"),
    ("from del to bom", "Delhi to Mumbai"),
    ("from tk to sy", "Tokyo to Sydney"),
    
    # Same location tests (should fail)
    ("from LA to Los Angeles", "SHOULD FAIL - Same location"),
    ("from NYC to New York", "SHOULD FAIL - Same location"),
    ("from India to India", "SHOULD FAIL - Same location"),
    ("from Mumbai to Bombay", "SHOULD FAIL - Same location (alias)"),
    
    # Valid full name tests
    ("from India to China", "Valid route"),
    ("from Los Angeles to Tokyo", "Valid route"),
    ("from Las Vegas to Miami", "Valid route"),
]

def test_abbreviations():
    print("=" * 80)
    print("TESTING CITY ABBREVIATIONS AND VALIDATION")
    print("=" * 80)
    
    # Import the abbreviation dictionary
    from web_app import LOCATION_ABBREVIATIONS, _expand_abbreviations
    
    print("\n1. ABBREVIATION DICTIONARY:")
    print("-" * 80)
    print(f"Total abbreviations: {len(LOCATION_ABBREVIATIONS)}")
    print("\nSample abbreviations:")
    for abbr in ['la', 'nyc', 'lv', 'sf', 'hk', 'sg', 'del', 'bom']:
        if abbr in LOCATION_ABBREVIATIONS:
            print(f"  {abbr.upper()} → {LOCATION_ABBREVIATIONS[abbr]}")
    
    print("\n2. ABBREVIATION EXPANSION TESTS:")
    print("-" * 80)
    test_inputs = [
        "from LA to NYC",
        "from lv to sf",
        "shipping from del to bom",
        "route from hk to sg",
        "from LA to los angeles",  # Mixed case
    ]
    
    for test_input in test_inputs:
        expanded = _expand_abbreviations(test_input)
        print(f"  '{test_input}'")
        print(f"  → '{expanded}'")
        print()
    
    print("\n3. LOCATION RECOGNITION TESTS:")
    print("-" * 80)
    from web_app import _infer_place_coords
    
    test_locations = [
        # Local database (should be fast)
        "LA", "LV", "NYC", "SF",
        "los angeles", "las vegas", "new york",
        "hk", "sg", "del", "bom",
        # API test cases (not in local database)
        "Prague", "Budapest", "Lisbon", "Vienna",
        "Zurich", "Edinburgh", "Dublin", "Athens"
    ]
    
    for loc in test_locations:
        place = _infer_place_coords(loc)
        if place:
            print(f"  ✓ '{loc}' → {place['name']} ({place['lat']:.4f}, {place['lon']:.4f})")
        else:
            print(f"  ✗ '{loc}' → NOT FOUND")
    
    print("\n4. SAME ORIGIN/DESTINATION VALIDATION:")
    print("-" * 80)
    from web_app import extract_real_world_shipping_info
    
    same_location_tests = [
        "from LA to Los Angeles",
        "from India to India",
        "from Mumbai to Bombay",
        "from NYC to New York",
    ]
    
    for test_query in same_location_tests:
        result = extract_real_world_shipping_info(test_query)
        if not result['success']:
            print(f"  ✓ '{test_query}'")
            print(f"    Error: {result['error']}")
        else:
            print(f"  ✗ '{test_query}' - Should have failed but didn't!")
        print()
    
    print("\n5. VALID ROUTE TESTS:")
    print("-" * 80)
    
    valid_tests = [
        "from LA to NYC",
        "from LV to SF",
        "from India to China",
        "from del to tk",
        # API-powered tests (cities not in local database)
        "from Prague to Vienna",
        "from Lisbon to Athens",
        "from Edinburgh to Dublin",
    ]
    
    for test_query in valid_tests:
        result = extract_real_world_shipping_info(test_query)
        if result['success']:
            route_meta = result.get('route_metadata', {})
            print(f"  ✓ '{test_query}'")
            print(f"    Route: {route_meta.get('origin')} → {route_meta.get('destination')}")
        else:
            print(f"  ✗ '{test_query}'")
            print(f"    Error: {result.get('error')}")
        print()
    
    print("\n6. API STATISTICS:")
    print("-" * 80)
    from web_app import _GEOCODING_CACHE
    
    api_results = [v for v in _GEOCODING_CACHE.values() if v and v.get('_source') == 'nominatim_api']
    local_count = len([v for v in _GEOCODING_CACHE.values() if not v or v.get('_source') != 'nominatim_api'])
    
    print(f"  Total API calls made: {len(api_results)}")
    print(f"  Cached results: {len(_GEOCODING_CACHE)}")
    print(f"  Locations resolved via API:")
    for result in api_results:
        print(f"    - {result['name']} ({result['lat']:.4f}, {result['lon']:.4f})")
    
    print("=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    test_abbreviations()
