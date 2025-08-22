#!/usr/bin/env python3
"""
Simple normalization demo showing before/after MinMaxScaler
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

print("⚖️ Data Normalization Demo")
print("=" * 50)

# Create sample data with very different scales
sample_data = {
    'price': [29.99, 199.99, 799.99, 1299.99, 49.99],
    'rating': [4.0, 4.5, 4.3, 4.6, 4.1],
    'review_count': [234, 2340, 5670, 3420, 456],
    'promotion_active': [0, 1, 0, 0, 1]
}

df = pd.DataFrame(sample_data)

print("BEFORE Normalization:")
print("Notice how different the scales are!")
print(df.to_string(index=False))

print("\nData ranges BEFORE:")
for col in df.columns:
    print(f"  {col}: {df[col].min()} to {df[col].max()}")

print("\n" + "-" * 50)
print("APPLYING MinMaxScaler...")
print("-" * 50)

# Apply MinMaxScaler
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df)
df_scaled = pd.DataFrame(scaled_data, columns=df.columns)

print("\nAFTER Normalization:")
print("Everything is now between 0 and 1!")
print(df_scaled.round(3).to_string(index=False))

print("\nData ranges AFTER:")
for i, col in enumerate(df.columns):
    print(f"  {col}: {scaled_data[:, i].min():.3f} to {scaled_data[:, i].max():.3f}")

print("\n🎯 What happened?")
print("   • Price went from $29-$1299 → 0.000-1.000")
print("   • Rating went from 4.0-4.6 → 0.000-1.000") 
print("   • Review count went from 234-5670 → 0.000-1.000")
print("   • Promotion stayed 0-1 → 0.000-1.000")

print("\n💡 Why this matters:")
print("   Without normalization, the model might think:")
print("   • Price is 300x more important than rating")
print("   • Review count is 1000x more important than promotion")
print("   \n   With normalization, all features are treated equally!")

print("\n🔧 The code:")
print("   scaler = MinMaxScaler()")
print("   scaled_data = scaler.fit_transform(original_data)")

print("\n✅ Now our neural network can learn properly!")
