#!/usr/bin/env python3
"""
AI Sales Prediction Demo
Complete implementation following the presentation slides
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("🤖 Building an AI to Predict Product Sales - Demo Implementation")
print("=" * 70)

# ============================================================================
# 1. DATA COLLECTION AND PREPROCESSING
# ============================================================================
print("\n📊 1. Data Collection and Preprocessing")
print("-" * 50)

# Load the datasets with validation
print("Loading datasets...")
try:
    products = pd.read_csv('sample_data/products.csv')
    sales = pd.read_csv('sample_data/sales.csv')
    trends = pd.read_csv('sample_data/trends.csv')
    print("✅ All datasets loaded successfully!")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find file - {e}")
    print("📁 Make sure you have the sample_data folder with CSV files")
    exit(1)
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

print(f"✅ Products dataset: {products.shape[0]} rows, {products.shape[1]} columns")
print(f"✅ Sales dataset: {sales.shape[0]} rows, {sales.shape[1]} columns")  
print(f"✅ Trends dataset: {trends.shape[0]} rows, {trends.shape[1]} columns")

# Merge the datasets
print("\nMerging datasets...")
merged_data = sales.merge(products, on='product_id').merge(trends[['date', 'trend_score']], on='date')
print(f"✅ Merged dataset: {merged_data.shape[0]} rows, {merged_data.shape[1]} columns")

# Display sample of merged data
print("\n📋 Sample of merged data:")
print(merged_data[['product_name', 'quantity_sold', 'price', 'trend_score']].head())

# ============================================================================
# 2. DATA NORMALIZATION
# ============================================================================
print("\n\n⚖️ 2. Data Normalization")
print("-" * 50)

# Prepare features for our model
feature_columns = ['price', 'rating', 'review_count', 'trend_score', 'promotion_active']
target_column = 'quantity_sold'

# Create feature matrix and target vector
X = merged_data[feature_columns].copy()
y = merged_data[target_column].copy()

print(f"Features selected: {feature_columns}")
print(f"Target variable: {target_column}")

# Show data before normalization
print(f"\n📈 Data ranges BEFORE normalization:")
for col in feature_columns:
    print(f"  {col}: {X[col].min():.2f} to {X[col].max():.2f}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply normalization using MinMaxScaler
print("\n🔄 Applying MinMaxScaler...")
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✅ Training data scaled: {X_train_scaled.shape}")
print(f"✅ Test data scaled: {X_test_scaled.shape}")

# Show data after normalization
print(f"\n📉 Data ranges AFTER normalization:")
for i, col in enumerate(feature_columns):
    print(f"  {col}: {X_train_scaled[:, i].min():.2f} to {X_train_scaled[:, i].max():.2f}")

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n\n🔧 3. Feature Engineering")
print("-" * 50)

def calculate_advanced_features(data):
    """Calculate advanced features for better predictions"""
    
    # Price percentile within category
    data['price_percentile'] = data.groupby('category')['price'].rank(pct=True)
    
    # Sales velocity (sales per day since launch)
    data['launch_date'] = pd.to_datetime(data['launch_date'])
    data['date'] = pd.to_datetime(data['date'])
    data['days_since_launch'] = (data['date'] - data['launch_date']).dt.days
    data['sales_velocity'] = data['quantity_sold'] / (data['days_since_launch'] + 1)
    
    # Brand strength (average rating across brand)
    brand_strength = data.groupby('brand')['rating'].mean()
    data['brand_strength'] = data['brand'].map(brand_strength)
    
    # Category competition (number of products in category)
    category_counts = data.groupby('category')['product_id'].nunique()
    data['category_competition'] = data['category'].map(category_counts)
    
    return data

# Apply feature engineering
print("Creating advanced features...")
enhanced_data = calculate_advanced_features(merged_data.copy())

# Add the new features to our model
additional_features = ['price_percentile', 'sales_velocity', 'brand_strength', 'category_competition']
all_features = feature_columns + additional_features

print(f"✅ Enhanced features: {all_features}")

# Update our feature matrix
X_enhanced = enhanced_data[all_features].copy()
X_train_enh, X_test_enh, y_train_enh, y_test_enh = train_test_split(X_enhanced, y, test_size=0.2, random_state=42)

# Scale the enhanced features
scaler_enhanced = MinMaxScaler()
X_train_enh_scaled = scaler_enhanced.fit_transform(X_train_enh)
X_test_enh_scaled = scaler_enhanced.transform(X_test_enh)

print(f"✅ Enhanced training data: {X_train_enh_scaled.shape}")

# ============================================================================
# 4. NEURAL NETWORK ARCHITECTURE
# ============================================================================
print("\n\n🧠 4. Neural Network Architecture")
print("-" * 50)

print("Building the neural network...")

# Create the model
model = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(X_train_enh_scaled.shape[1],)),
    keras.layers.Dropout(0.2),  # Add dropout for regularization
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1)  # Output layer for regression
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='mse',  # Mean Squared Error for regression
    metrics=['mae']  # Mean Absolute Error
)

print("✅ Model architecture:")
model.summary()

print("\n🧠 Architecture explanation:")
print("  • Input layer: Takes our", X_train_enh_scaled.shape[1], "features")
print("  • Hidden layer 1: 128 neurons with ReLU activation")
print("  • Hidden layer 2: 64 neurons with ReLU activation") 
print("  • Hidden layer 3: 32 neurons with ReLU activation")
print("  • Output layer: 1 neuron for sales quantity prediction")
print("  • Dropout layers: Prevent overfitting")

# ============================================================================
# 5. TRAINING AND VALIDATION
# ============================================================================
print("\n\n🏋️ 5. Training and Validation")
print("-" * 50)

print("Training the model...")

# Set up early stopping
early_stopping = keras.callbacks.EarlyStopping(
    patience=10, 
    restore_best_weights=True,
    verbose=1
)

# Train the model
history = model.fit(
    X_train_enh_scaled, y_train_enh,
    epochs=100,  # Reduced for demo
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

print("✅ Training completed!")

# Plot training history
print("\n📊 Visualizing training progress...")
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Time')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('Model Accuracy Over Time')
plt.xlabel('Epoch')
plt.ylabel('Mean Absolute Error')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_progress.png', dpi=300, bbox_inches='tight')
plt.show()
print("📈 Training progress saved as 'training_progress.png'")

# Evaluate the model
train_loss, train_mae = model.evaluate(X_train_enh_scaled, y_train_enh, verbose=0)
test_loss, test_mae = model.evaluate(X_test_enh_scaled, y_test_enh, verbose=0)

print(f"\n📊 Model Performance:")
print(f"  Training MAE: {train_mae:.2f}")
print(f"  Test MAE: {test_mae:.2f}")

# ============================================================================
# 6. PREDICTION AND INTERPRETATION
# ============================================================================
print("\n\n🔮 6. Prediction and Interpretation")
print("-" * 50)

def make_prediction(product_data, seasonal_effect=0, marketing_effect=0, trend_effect=0):
    """Make a sales prediction with additional adjustments"""
    
    # Scale the input data
    input_scaled = scaler_enhanced.transform(product_data)
    
    # Get base prediction from model
    base_prediction = model.predict(input_scaled, verbose=0)[0][0]
    
    # Apply additional effects
    adjusted_prediction = base_prediction + seasonal_effect + marketing_effect + trend_effect
    
    # Ensure prediction is not negative
    final_prediction = max(0, adjusted_prediction)
    
    return round(final_prediction)

# Example prediction
print("Making a sample prediction...")

# Get a sample product for prediction
sample_product = X_test_enh.iloc[0:1].copy()
actual_sales = y_test_enh.iloc[0]

print(f"\n📦 Sample Product Features:")
for feature, value in zip(all_features, sample_product.iloc[0]):
    print(f"  {feature}: {value:.3f}")

# Make prediction
predicted_sales = make_prediction(
    sample_product, 
    seasonal_effect=2,   # Summer boost
    marketing_effect=1,  # Active campaign
    trend_effect=1       # Positive trend
)

print(f"\n🎯 Prediction Results:")
print(f"  Actual sales: {actual_sales}")
print(f"  Predicted sales: {predicted_sales}")
print(f"  Difference: {abs(actual_sales - predicted_sales)}")

# ============================================================================
# DEMO: PREDICT FOR NEW PRODUCT
# ============================================================================
print("\n\n🚀 DEMO: Predicting for a New Product")
print("-" * 50)

# Create a hypothetical new product
new_product_data = pd.DataFrame({
    'price': [249.99],
    'rating': [4.5],
    'review_count': [150],
    'trend_score': [0.85],
    'promotion_active': [1],
    'price_percentile': [0.75],  # 75th percentile in category
    'sales_velocity': [5.2],     # Good sales velocity
    'brand_strength': [4.3],     # Strong brand
    'category_competition': [8]   # Moderate competition
})

print("🆕 New Product Profile:")
for feature, value in zip(all_features, new_product_data.iloc[0]):
    print(f"  {feature}: {value}")

# Make prediction for new product
new_prediction = make_prediction(
    new_product_data,
    seasonal_effect=3,    # Holiday season
    marketing_effect=2,   # Big marketing push
    trend_effect=1        # Positive market trend
)

print(f"\n🔮 Sales Prediction: {new_prediction} units")
print(f"💰 Estimated Revenue: ${new_prediction * new_product_data.iloc[0]['price']:,.2f}")

print("\n" + "=" * 70)
print("🎉 Demo completed! The AI model is ready to predict product sales.")
print("=" * 70)
