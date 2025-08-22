#!/usr/bin/env python3
"""
Unsupervised Learning Demo - What if we used clustering instead?
Shows customer segmentation and product clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

print("🔍 Unsupervised Learning Demo")
print("What if we used clustering instead of supervised learning?")
print("=" * 70)

# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================
print("\n📊 Loading Data for Unsupervised Analysis")
print("-" * 50)

try:
    products = pd.read_csv('sample_data/products.csv')
    sales = pd.read_csv('sample_data/sales.csv')
    trends = pd.read_csv('sample_data/trends.csv')
    
    # Merge datasets
    merged_data = sales.merge(products, on='product_id').merge(trends[['date', 'trend_score']], on='date')
    print(f"✅ Data loaded: {merged_data.shape[0]} records")
    
except FileNotFoundError:
    print("❌ Sample data not found. Creating synthetic data for demo...")
    # Create synthetic data for demo purposes
    np.random.seed(42)
    n_products = 100
    
    merged_data = pd.DataFrame({
        'product_id': [f'P{i:03d}' for i in range(1, n_products+1)],
        'price': np.random.uniform(20, 1000, n_products),
        'rating': np.random.uniform(3.5, 5.0, n_products),
        'review_count': np.random.randint(50, 5000, n_products),
        'quantity_sold': np.random.randint(1, 50, n_products),
        'category': np.random.choice(['Electronics', 'Sports', 'Home', 'Fashion'], n_products),
        'brand': np.random.choice(['BrandA', 'BrandB', 'BrandC', 'BrandD'], n_products),
        'trend_score': np.random.uniform(0.1, 1.0, n_products)
    })
    print(f"✅ Synthetic data created: {merged_data.shape[0]} records")

# ============================================================================
# 1. CUSTOMER SEGMENTATION (if we had customer data)
# ============================================================================
print("\n\n👥 1. Customer Segmentation Example")
print("-" * 50)

# Create synthetic customer data based on purchasing patterns
print("Creating customer profiles based on purchasing behavior...")

# Aggregate customer behavior (simulate)
customer_data = []
for customer_id in range(1, 51):  # 50 customers
    # Simulate customer preferences
    avg_price = np.random.uniform(50, 500)
    total_purchases = np.random.randint(5, 50)
    category_preference = np.random.choice(['Electronics', 'Sports', 'Home', 'Fashion'])
    
    customer_data.append({
        'customer_id': f'C{customer_id:03d}',
        'avg_purchase_price': avg_price,
        'total_purchases': total_purchases,
        'price_sensitivity': 1 / (avg_price / 100),  # Higher = more price sensitive
        'category_focus': ['Electronics', 'Sports', 'Home', 'Fashion'].index(category_preference)
    })

customers_df = pd.DataFrame(customer_data)

# Prepare features for clustering
customer_features = ['avg_purchase_price', 'total_purchases', 'price_sensitivity', 'category_focus']
X_customers = customers_df[customer_features]

# Standardize the data
scaler_customers = StandardScaler()
X_customers_scaled = scaler_customers.fit_transform(X_customers)

# Apply K-Means clustering
n_clusters = 4
kmeans_customers = KMeans(n_clusters=n_clusters, random_state=42)
customer_clusters = kmeans_customers.fit_predict(X_customers_scaled)

customers_df['cluster'] = customer_clusters

print(f"✅ Found {n_clusters} customer segments:")
for cluster in range(n_clusters):
    cluster_data = customers_df[customers_df['cluster'] == cluster]
    print(f"\n📊 Segment {cluster + 1}: ({len(cluster_data)} customers)")
    print(f"   Avg Purchase Price: ${cluster_data['avg_purchase_price'].mean():.2f}")
    print(f"   Avg Total Purchases: {cluster_data['total_purchases'].mean():.1f}")
    print(f"   Price Sensitivity: {cluster_data['price_sensitivity'].mean():.2f}")

# Visualize customer segments
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.scatter(customers_df['avg_purchase_price'], customers_df['total_purchases'], 
           c=customer_clusters, cmap='viridis', alpha=0.7)
plt.xlabel('Average Purchase Price ($)')
plt.ylabel('Total Purchases')
plt.title('Customer Segments: Price vs Volume')
plt.colorbar(label='Cluster')

plt.subplot(1, 2, 2)
cluster_counts = customers_df['cluster'].value_counts().sort_index()
plt.pie(cluster_counts.values, labels=[f'Segment {i+1}' for i in range(n_clusters)], 
        autopct='%1.1f%%', startangle=90)
plt.title('Customer Segment Distribution')

plt.tight_layout()
plt.savefig('customer_segments.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 2. PRODUCT CLUSTERING
# ============================================================================
print("\n\n📦 2. Product Clustering Analysis")
print("-" * 50)

print("Grouping products by similarity (without knowing categories)...")

# Select features for product clustering
product_features = ['price', 'rating', 'review_count', 'quantity_sold', 'trend_score']
X_products = merged_data[product_features].copy()

# Handle any missing values
X_products = X_products.fillna(X_products.mean())

# Standardize the data
scaler_products = StandardScaler()
X_products_scaled = scaler_products.fit_transform(X_products)

# Apply K-Means clustering
n_product_clusters = 5
kmeans_products = KMeans(n_clusters=n_product_clusters, random_state=42)
product_clusters = kmeans_products.fit_predict(X_products_scaled)

merged_data['discovered_cluster'] = product_clusters

print(f"✅ Discovered {n_product_clusters} product groups:")
for cluster in range(n_product_clusters):
    cluster_data = merged_data[merged_data['discovered_cluster'] == cluster]
    print(f"\n🏷️ Group {cluster + 1}: ({len(cluster_data)} products)")
    print(f"   Avg Price: ${cluster_data['price'].mean():.2f}")
    print(f"   Avg Rating: {cluster_data['rating'].mean():.2f}")
    print(f"   Avg Sales: {cluster_data['quantity_sold'].mean():.1f} units")
    if 'category' in cluster_data.columns:
        top_category = cluster_data['category'].mode().iloc[0] if len(cluster_data) > 0 else 'Unknown'
        print(f"   Most Common Category: {top_category}")

# ============================================================================
# 3. ANOMALY DETECTION
# ============================================================================
print("\n\n🚨 3. Anomaly Detection")
print("-" * 50)

print("Looking for unusual products that don't fit normal patterns...")

# Calculate distance from cluster centers
cluster_centers = kmeans_products.cluster_centers_
distances = []

for i, point in enumerate(X_products_scaled):
    cluster = product_clusters[i]
    center = cluster_centers[cluster]
    distance = np.linalg.norm(point - center)
    distances.append(distance)

merged_data['anomaly_score'] = distances

# Find top anomalies
anomaly_threshold = np.percentile(distances, 90)  # Top 10% as anomalies
anomalies = merged_data[merged_data['anomaly_score'] > anomaly_threshold]

print(f"🔍 Found {len(anomalies)} potential anomalies:")
for _, anomaly in anomalies.head().iterrows():
    print(f"   Product {anomaly.get('product_id', 'Unknown')}: "
          f"${anomaly['price']:.2f}, {anomaly['rating']:.1f}★, "
          f"{anomaly['quantity_sold']} sold")

# ============================================================================
# 4. VISUALIZATION DASHBOARD
# ============================================================================
print("\n\n📊 4. Creating Analysis Dashboard")
print("-" * 50)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Product clusters by price and rating
axes[0, 0].scatter(merged_data['price'], merged_data['rating'], 
                  c=product_clusters, cmap='tab10', alpha=0.7)
axes[0, 0].set_xlabel('Price ($)')
axes[0, 0].set_ylabel('Rating')
axes[0, 0].set_title('Product Clusters: Price vs Rating')

# Product clusters by sales and reviews
axes[0, 1].scatter(merged_data['review_count'], merged_data['quantity_sold'], 
                  c=product_clusters, cmap='tab10', alpha=0.7)
axes[0, 1].set_xlabel('Review Count')
axes[0, 1].set_ylabel('Quantity Sold')
axes[0, 1].set_title('Product Clusters: Reviews vs Sales')

# Anomaly scores
axes[1, 0].hist(merged_data['anomaly_score'], bins=20, alpha=0.7, color='skyblue')
axes[1, 0].axvline(anomaly_threshold, color='red', linestyle='--', label='Anomaly Threshold')
axes[1, 0].set_xlabel('Anomaly Score')
axes[1, 0].set_ylabel('Count')
axes[1, 0].set_title('Distribution of Anomaly Scores')
axes[1, 0].legend()

# Cluster sizes
cluster_sizes = pd.Series(product_clusters).value_counts().sort_index()
axes[1, 1].bar(range(len(cluster_sizes)), cluster_sizes.values, color='lightgreen')
axes[1, 1].set_xlabel('Cluster')
axes[1, 1].set_ylabel('Number of Products')
axes[1, 1].set_title('Products per Cluster')
axes[1, 1].set_xticks(range(len(cluster_sizes)))
axes[1, 1].set_xticklabels([f'Group {i+1}' for i in range(len(cluster_sizes))])

plt.tight_layout()
plt.savefig('unsupervised_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 5. INSIGHTS AND RECOMMENDATIONS
# ============================================================================
print("\n\n💡 5. Unsupervised Learning Insights")
print("-" * 50)

print("🎯 What we discovered without any labels:")
print(f"   • {n_clusters} distinct customer segments with different buying patterns")
print(f"   • {n_product_clusters} natural product groups based on characteristics")
print(f"   • {len(anomalies)} products that don't fit normal patterns (potential issues or opportunities)")

print("\n🔗 How this could enhance our supervised model:")
print("   • Train separate prediction models for each customer segment")
print("   • Use cluster information as additional features")
print("   • Focus anomaly detection on unusual sales patterns")
print("   • Discover new product categories we didn't know existed")

print("\n🚀 Next steps:")
print("   • Combine clustering results with supervised learning")
print("   • Use customer segments for personalized predictions")
print("   • Monitor anomalies for business opportunities")
print("   • Validate discovered patterns with domain experts")

print("\n" + "=" * 70)
print("🎉 Unsupervised analysis complete!")
print("💾 Visualizations saved: customer_segments.png, unsupervised_analysis.png")
print("=" * 70)
