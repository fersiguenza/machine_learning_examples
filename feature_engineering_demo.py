#!/usr/bin/env python3
"""
Quick feature engineering examples for the presentation
"""

import pandas as pd
import numpy as np

# Sample data creation for feature engineering demo
print("🔧 Feature Engineering Examples")
print("=" * 50)

# Create sample retail data
sample_data = {
    'product_id': ['P001', 'P002', 'P003', 'P004', 'P005'],
    'price': [299.99, 129.99, 199.99, 799.99, 49.99],
    'category': ['Electronics', 'Sports', 'Appliances', 'Electronics', 'Sports'],
    'brand': ['TechBrand', 'SportFit', 'BrewMaster', 'TechBrand', 'FitLife'],
    'rating': [4.5, 4.2, 4.7, 4.3, 4.1],
    'launch_date': ['2023-01-15', '2023-02-10', '2022-11-20', '2023-03-05', '2023-01-28'],
    'current_date': ['2023-08-01', '2023-08-01', '2023-08-01', '2023-08-01', '2023-08-01'],
    'quantity_sold': [15, 8, 12, 5, 25]
}

df = pd.DataFrame(sample_data)
df['launch_date'] = pd.to_datetime(df['launch_date'])
df['current_date'] = pd.to_datetime(df['current_date'])

print("Original data:")
print(df[['product_id', 'price', 'category', 'rating', 'quantity_sold']].to_string(index=False))

print("\n" + "=" * 50)
print("CREATING ENGINEERED FEATURES")
print("=" * 50)

# 1. Price Percentile within Category
print("\n1. Price Percentile within Category:")
df['price_percentile'] = df.groupby('category')['price'].rank(pct=True)
print("   This shows where a product's price ranks within its category (0-1 scale)")
for _, row in df.iterrows():
    print(f"   {row['product_id']}: ${row['price']:.2f} in {row['category']} = {row['price_percentile']:.2f} percentile")

# 2. Sales Velocity
print("\n2. Sales Velocity (sales per day):")
df['days_since_launch'] = (df['current_date'] - df['launch_date']).dt.days
df['sales_velocity'] = df['quantity_sold'] / df['days_since_launch']
print("   This measures how fast a product sells relative to how long it's been available")
for _, row in df.iterrows():
    print(f"   {row['product_id']}: {row['quantity_sold']} units ÷ {row['days_since_launch']} days = {row['sales_velocity']:.2f} units/day")

# 3. Brand Strength
print("\n3. Brand Strength (average brand rating):")
brand_strength = df.groupby('brand')['rating'].mean()
df['brand_strength'] = df['brand'].map(brand_strength)
print("   This captures how strong the brand is overall")
for brand, strength in brand_strength.items():
    print(f"   {brand}: {strength:.2f} average rating")

# 4. Category Competition
print("\n4. Category Competition (products per category):")
category_competition = df.groupby('category')['product_id'].count()
df['category_competition'] = df['category'].map(category_competition)
print("   This shows how crowded each category is")
for category, count in category_competition.items():
    print(f"   {category}: {count} products")

# 5. Seasonal Factor (example)
print("\n5. Seasonal Factor (example for August):")
# August is summer - good for sports, okay for electronics
seasonal_factors = {
    'Sports': 1.2,      # 20% boost in summer
    'Electronics': 0.9,  # 10% decrease in summer
    'Appliances': 1.0    # No seasonal effect
}
df['seasonal_factor'] = df['category'].map(seasonal_factors)
print("   This adjusts for seasonal trends")
for category, factor in seasonal_factors.items():
    print(f"   {category}: {factor}x multiplier in August")

print("\n" + "=" * 50)
print("FINAL ENGINEERED DATASET")
print("=" * 50)

# Show the final result
engineered_features = ['product_id', 'price_percentile', 'sales_velocity', 
                      'brand_strength', 'category_competition', 'seasonal_factor']
print(df[engineered_features].to_string(index=False))

print("\n🎯 These features help the model understand:")
print("   • How premium/budget a product is (price_percentile)")
print("   • How fast it's selling (sales_velocity)")  
print("   • Brand reputation (brand_strength)")
print("   • Market competition (category_competition)")
print("   • Seasonal effects (seasonal_factor)")

print("\n💡 The model can now make smarter predictions based on these insights!")

# Example prediction input
print("\n" + "=" * 50)
print("EXAMPLE: CREATING INPUT FOR NEW PRODUCT")
print("=" * 50)

input_data = pd.DataFrame({
    'price_percentile': [0.75],      # 75th percentile = premium product
    'sales_velocity': [5.2],         # Selling 5.2 units per day = good
    'seasonal_factor': [1.1],        # 10% seasonal boost
    'brand_strength': [4.3],         # Strong brand (4.3/5 rating)
    'category_competition': [8],     # 8 competitors in category
})

print("New product features:")
for feature, value in zip(input_data.columns, input_data.iloc[0]):
    print(f"   {feature}: {value}")

print("\n🚀 This data would be fed into our neural network for prediction!")
