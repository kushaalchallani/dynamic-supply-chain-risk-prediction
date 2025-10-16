"""
Test the expanded country/city recognition system
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import the coordinate lookup function from web_app
from web_app import _infer_place_coords, PLACE_COORDS

print("=" * 70)
print("COUNTRY/CITY RECOGNITION SYSTEM TEST")
print("=" * 70)

# Test cases
test_queries = [
    "India",
    "China",
    "Los Angeles",
    "LA",
    "Mumbai",
    "Bombay",
    "Tokyo",
    "Japan",
    "New York",
    "London",
    "Sydney",
    "Dubai",
    "Singapore",
    "Shanghai",
    "Germany",
    "Paris",
    "Moscow",
    "Seoul",
    "Bangkok",
    "São Paulo",
]

print(f"\nTotal locations in database: {len(PLACE_COORDS)}")
print("\nTesting location recognition:\n")

for query in test_queries:
    result = _infer_place_coords(query)
    if result:
        print(f"✓ '{query:20s}' → {result['name']:30s} ({result['lat']:.4f}, {result['lon']:.4f}) - {result['country']}")
    else:
        print(f"✗ '{query:20s}' → NOT FOUND")

print("\n" + "=" * 70)
print("ROUTE EXAMPLES")
print("=" * 70)

# Test some realistic routes
routes = [
    ("India", "China"),
    ("Mumbai", "Singapore"),
    ("Los Angeles", "Tokyo"),
    ("London", "Sydney"),
    ("Dubai", "Singapore"),
    ("Shanghai", "Germany"),
]

print("\nTesting route coordinate lookup:\n")
for origin, dest in routes:
    o_place = _infer_place_coords(origin)
    d_place = _infer_place_coords(dest)
    
    if o_place and d_place:
        print(f"✓ {origin:15s} → {dest:15s}")
        print(f"  Origin:      {o_place['name']:30s} ({o_place['lat']:.2f}, {o_place['lon']:.2f})")
        print(f"  Destination: {d_place['name']:30s} ({d_place['lat']:.2f}, {d_place['lon']:.2f})")
        
        # Calculate rough distance
        from math import radians, sin, cos, sqrt, asin
        R = 6371  # Earth radius in km
        lat1, lon1 = radians(o_place['lat']), radians(o_place['lon'])
        lat2, lon2 = radians(d_place['lat']), radians(d_place['lon'])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        distance = R * c
        print(f"  Distance: ~{distance:,.0f} km\n")
    else:
        print(f"✗ {origin:15s} → {dest:15s} - INCOMPLETE")

print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)
