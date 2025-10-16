"""
Test the natural query understanding - "send package from India to Xiaomi"
"""
from real_world_data import get_company_data, is_real_company

# Test 1: Check if Xiaomi is recognized
print("Test 1: Is Xiaomi a real company?")
print(f"Result: {is_real_company('Xiaomi')}")

# Test 2: Get Xiaomi's data
print("\nTest 2: Get Xiaomi company data:")
xiaomi_data = get_company_data('Xiaomi')
if xiaomi_data:
    print(f"Official Name: {xiaomi_data['official_name']}")
    print(f"Headquarters: {xiaomi_data['headquarters']}")
    print(f"Supplier Tier: {xiaomi_data['supplier_tier']}")
else:
    print("No data found")

# Test 3: Simulate natural query parsing
print("\nTest 3: Parse natural query 'send package from India to Xiaomi':")
message = "send package from India to Xiaomi"
print(f"User says: '{message}'")
print("\nExpected behavior:")
print("- Detect origin: India")
print("- Detect company: Xiaomi")
print("- Resolve destination: China (Xiaomi HQ)")
print("- Analysis name: 'Shipment to Xiaomi Corporation'")
print("\nThis should perform a route risk analysis from India → China")
print("with Xiaomi's actual company profile applied")
