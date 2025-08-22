#!/usr/bin/env python3
"""
Model Monitoring Demo - How to track AI performance over time
Shows data validation and model drift detection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("📈 Model Monitoring & Validation Demo")
print("How to ensure your AI stays accurate over time")
print("=" * 70)

# ============================================================================
# DATA VALIDATION CHECKS
# ============================================================================
print("\n✅ 1. Data Validation Pipeline")
print("-" * 50)

def validate_data(df, expected_columns, data_name="dataset"):
    """Comprehensive data validation"""
    print(f"🔍 Validating {data_name}...")
    
    issues = []
    
    # Check for missing columns
    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        issues.append(f"Missing columns: {missing_cols}")
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        issues.append(f"Missing values found: {missing_values[missing_values > 0].to_dict()}")
    
    # Check for duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        issues.append(f"Found {duplicates} duplicate rows")
    
    # Data type validation
    numeric_columns = ['price', 'rating', 'quantity_sold']
    for col in numeric_columns:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                issues.append(f"Column {col} should be numeric")
    
    # Range validation
    if 'rating' in df.columns:
        invalid_ratings = df[(df['rating'] < 1) | (df['rating'] > 5)]
        if len(invalid_ratings) > 0:
            issues.append(f"Found {len(invalid_ratings)} invalid ratings (should be 1-5)")
    
    if 'price' in df.columns:
        negative_prices = df[df['price'] < 0]
        if len(negative_prices) > 0:
            issues.append(f"Found {len(negative_prices)} negative prices")
    
    # Report results
    if issues:
        print(f"❌ {data_name} validation failed:")
        for issue in issues:
            print(f"   • {issue}")
        return False
    else:
        print(f"✅ {data_name} validation passed!")
        return True

# Create sample data with some issues for demonstration
print("Creating sample datasets for validation demo...")

# Good data
good_data = pd.DataFrame({
    'product_id': ['P001', 'P002', 'P003'],
    'price': [299.99, 129.99, 199.99],
    'rating': [4.5, 4.2, 4.7],
    'quantity_sold': [15, 8, 12]
})

# Problematic data
bad_data = pd.DataFrame({
    'product_id': ['P001', 'P002', 'P003', 'P002'],  # Duplicate
    'price': [299.99, -50.00, 199.99, -50.00],  # Negative price
    'rating': [4.5, 6.0, None, 6.0],  # Invalid rating, missing value
    'quantity_sold': [15, 8, 12, 8]  # Added fourth element
})

expected_cols = ['product_id', 'price', 'rating', 'quantity_sold']

# Validate both datasets
validate_data(good_data, expected_cols, "Good Dataset")
print()
validate_data(bad_data, expected_cols, "Problematic Dataset")

# ============================================================================
# MODEL PERFORMANCE OVER TIME
# ============================================================================
print("\n\n📊 2. Model Performance Monitoring")
print("-" * 50)

print("Simulating model performance over 12 months...")

# Simulate 12 months of model performance
dates = [datetime.now() - timedelta(days=30*i) for i in range(12, 0, -1)]
months = [date.strftime('%Y-%m') for date in dates]

# Simulate performance degradation over time
np.random.seed(42)
base_accuracy = 0.85
degradation_rate = 0.01  # 1% degradation per month

monthly_accuracy = []
monthly_mae = []
data_drift_score = []

for i in range(12):
    # Accuracy decreases over time
    accuracy = base_accuracy - (degradation_rate * i) + np.random.normal(0, 0.02)
    accuracy = max(0.65, min(0.95, accuracy))  # Keep in reasonable range
    
    # MAE increases as accuracy decreases
    mae = 3.0 + (1 - accuracy) * 10 + np.random.normal(0, 0.3)
    mae = max(1.0, mae)
    
    # Data drift increases over time
    drift = i * 0.1 + np.random.normal(0, 0.05)
    drift = max(0, min(1.0, drift))
    
    monthly_accuracy.append(accuracy)
    monthly_mae.append(mae)
    data_drift_score.append(drift)

# Create performance DataFrame
performance_df = pd.DataFrame({
    'month': months,
    'accuracy': monthly_accuracy,
    'mae': monthly_mae,
    'data_drift': data_drift_score
})

print("📈 Monthly Performance Summary:")
print(performance_df.round(3).to_string(index=False))

# Detect performance issues
print("\n🚨 Performance Alerts:")
accuracy_threshold = 0.75
mae_threshold = 5.0
drift_threshold = 0.5

alerts = []
for _, row in performance_df.iterrows():
    if row['accuracy'] < accuracy_threshold:
        alerts.append(f"{row['month']}: Low accuracy ({row['accuracy']:.3f})")
    if row['mae'] > mae_threshold:
        alerts.append(f"{row['month']}: High error rate ({row['mae']:.1f})")
    if row['data_drift'] > drift_threshold:
        alerts.append(f"{row['month']}: Data drift detected ({row['data_drift']:.3f})")

if alerts:
    for alert in alerts:
        print(f"   ⚠️ {alert}")
else:
    print("   ✅ No performance issues detected")

# ============================================================================
# VISUALIZATION DASHBOARD
# ============================================================================
print("\n\n📊 3. Performance Dashboard")
print("-" * 50)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Accuracy over time
axes[0, 0].plot(performance_df['month'], performance_df['accuracy'], 
               marker='o', linewidth=2, markersize=6)
axes[0, 0].axhline(y=accuracy_threshold, color='red', linestyle='--', 
                  label=f'Threshold ({accuracy_threshold})')
axes[0, 0].set_title('Model Accuracy Over Time')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# MAE over time
axes[0, 1].plot(performance_df['month'], performance_df['mae'], 
               marker='s', linewidth=2, markersize=6, color='orange')
axes[0, 1].axhline(y=mae_threshold, color='red', linestyle='--', 
                  label=f'Threshold ({mae_threshold})')
axes[0, 1].set_title('Mean Absolute Error Over Time')
axes[0, 1].set_ylabel('MAE')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Data drift
axes[1, 0].plot(performance_df['month'], performance_df['data_drift'], 
               marker='^', linewidth=2, markersize=6, color='purple')
axes[1, 0].axhline(y=drift_threshold, color='red', linestyle='--', 
                  label=f'Threshold ({drift_threshold})')
axes[1, 0].set_title('Data Drift Score Over Time')
axes[1, 0].set_ylabel('Drift Score')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Performance status heatmap
months_short = [m.split('-')[1] for m in months]
status_matrix = []
for _, row in performance_df.iterrows():
    status = []
    status.append(1 if row['accuracy'] >= accuracy_threshold else 0)  # Accuracy OK
    status.append(1 if row['mae'] <= mae_threshold else 0)  # MAE OK
    status.append(1 if row['data_drift'] <= drift_threshold else 0)  # Drift OK
    status_matrix.append(status)

im = axes[1, 1].imshow(np.array(status_matrix).T, cmap='RdYlGn', aspect='auto')
axes[1, 1].set_title('Performance Status Heatmap')
axes[1, 1].set_xlabel('Month')
axes[1, 1].set_xticks(range(len(months_short)))
axes[1, 1].set_xticklabels(months_short)
axes[1, 1].set_yticks(range(3))
axes[1, 1].set_yticklabels(['Accuracy', 'MAE', 'Data Drift'])

# Add colorbar
cbar = plt.colorbar(im, ax=axes[1, 1])
cbar.set_label('Status (Green=Good, Red=Issue)')

plt.tight_layout()
plt.savefig('model_monitoring_dashboard.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# AUTOMATED MONITORING RECOMMENDATIONS
# ============================================================================
print("\n\n🤖 4. Automated Monitoring Setup")
print("-" * 50)

print("📋 Recommended monitoring schedule:")
print("   🔄 Daily:")
print("      • Data quality checks")
print("      • Prediction volume monitoring")
print("      • Error rate tracking")
print("")
print("   📅 Weekly:")
print("      • Model accuracy assessment")
print("      • Feature drift detection")
print("      • Performance trend analysis")
print("")
print("   📆 Monthly:")
print("      • Full model retraining evaluation")
print("      • Data distribution analysis")
print("      • Business impact assessment")

print("\n🚨 Alert conditions:")
print("   • Accuracy drops below 75%")
print("   • MAE increases above 5.0")
print("   • Data drift score exceeds 0.5")
print("   • Prediction volume changes by >30%")

print("\n🔧 Automated responses:")
print("   • Minor drift: Retrain with recent data")
print("   • Major drift: Full model redesign")
print("   • Data quality issues: Stop predictions until fixed")
print("   • Performance degradation: A/B test new model")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n\n💡 Key Takeaways")
print("-" * 50)

print("🎯 Why monitoring matters:")
print("   • Models degrade over time as patterns change")
print("   • Data quality issues can break predictions")
print("   • Early detection prevents business impact")
print("   • Continuous improvement maintains accuracy")

print("\n🛠️ Implementation tips:")
print("   • Set up automated data validation pipelines")
print("   • Monitor both technical and business metrics")
print("   • Create clear escalation procedures")
print("   • Document all model changes and their impact")

print("\n" + "=" * 70)
print("🎉 Monitoring demo complete!")
print("💾 Dashboard saved: model_monitoring_dashboard.png")
print("📊 Your AI is now equipped for long-term success!")
print("=" * 70)
