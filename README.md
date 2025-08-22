# AI Sales Prediction Demo

This directory contains all the code and sample data for the technical AI presentation demo.

These are educational demo scripts that train machine learning models on-demand when executed. Each script demonstrates different aspects of the ML pipeline without saving trained models to disk, making them perfect for learning and experimentation.

**To save a trained model, add these lines:**
```python
import joblib
joblib.dump(model, 'trained_model.pkl')
# To load: model = joblib.load('trained_model.pkl')
```

## 🚀 Quick Start

1. **Create virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the main demo:**
   ```bash
   python sales_prediction_demo.py
   ```

## 📁 Files Overview

### Sample Data
- `sample_data/products.csv` - Product catalog with prices, ratings, categories
- `sample_data/sales.csv` - Historical sales transactions  
- `sample_data/trends.csv` - Market trends and external factors

### Demo Scripts
- `sales_prediction_demo.py` - **Main demo** - Complete ML pipeline implementation
- `normalization_demo.py` - Shows MinMaxScaler before/after example
- `feature_engineering_demo.py` - Demonstrates feature creation process
- `model_comparison_demo.py` - Compares different ML algorithms
- `model_monitoring_demo.py` - Model performance tracking and validation
- `unsupervised_demo.py` - Unsupervised learning techniques

### Requirements
- `requirements.txt` - Python dependencies
