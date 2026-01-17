import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings

warnings.filterwarnings('ignore')

# --- 1. Data Loading and Preprocessing ---
def load_data(filepath):
    print("Loading data...")
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    print(f"Loaded {len(df)} rows.")
    return df

# --- 2. Feature Engineering ---
def engineer_features(df):
    print("Engineering features...")
    # Extract temporal features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    
    # Calculate daily revenue per product for trend analysis later
    daily_sales = df.groupby(['date', 'product_id'])['units_sold'].sum().reset_index()
    
    return df

# --- 3. Customer Segmentation (Clustering) ---
def perform_customer_segmentation(df):
    print("\n--- Customer Segmentation ---")
    # Aggregating customer data
    cust_agg = df.groupby('customer_id').agg({
        'revenue': 'sum',           # Monetary
        'units_sold': 'sum',        # Frequency (proxy)
        'discount': 'mean',         # Price sensitivity proxy
        'customer_age': 'first'
    }).rename(columns={'revenue': 'total_spend', 'units_sold': 'total_units', 'discount': 'avg_discount'})
    
    # Preprocessing
    scaler = StandardScaler()
    features = ['total_spend', 'total_units', 'avg_discount', 'customer_age']
    scaled_data = scaler.fit_transform(cust_agg[features])
    
    # KMeans Clustering
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    cust_agg['segment'] = kmeans.fit_predict(scaled_data)
    
    # Analyze segments
    segment_summary = cust_agg.groupby('segment')[features].mean()
    print("Segment Profiles (Mean Values):")
    print(segment_summary)
    
    return cust_agg, segment_summary

# --- 4. Demand Prediction (Regression) ---
def perform_demand_prediction(df):
    print("\n--- Demand Prediction Model ---")
    # Modeling demand for Product P001 (example)
    target_product = "P001"
    prod_data = df[df['product_id'] == target_product].copy()
    
    # Features and Target
    feature_cols = ['price', 'competitor_price', 'discount', 'day_of_week', 'month']
    X = prod_data[feature_cols]
    y = prod_data['units_sold']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model
    # Using Random Forest for non-linearity
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluation
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"Model Performance for {target_product}:")
    print(f"MSE: {mse:.4f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Feature Importance
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nFeature Importance:")
    print(importances)
    
    return model, importances

# --- 5. Trend Analysis (Time Series) ---
def analyze_trends(df):
    print("\n--- Trend Analysis ---")
    # Total daily revenue
    daily_revenue = df.groupby('date')['revenue'].sum()  # Series with DatetimeIndex
    daily_revenue = daily_revenue.asfreq('D').fillna(0) # Ensure no missing dates
    
    # Decompose
    result = seasonal_decompose(daily_revenue, model='additive', period=365)
    
    # Plotting Trend
    plt.figure(figsize=(12, 6))
    plt.plot(result.trend, label='Trend', color='blue')
    plt.title('Market Trend (Daily Revenue 2-Year Trend)')
    plt.xlabel('Date')
    plt.ylabel('Revenue')
    plt.legend()
    plt.grid(True)
    plt.savefig('sales_trend.png')
    print("Saved trend plot to 'sales_trend.png'")
    
    return daily_revenue

# --- 6. Visualization & Main Execution ---
def main():
    data_file = "market_data.csv"
    
    # 1. Load
    try:
        df = load_data(data_file)
    except FileNotFoundError:
        print(f"Error: {data_file} not found. Please run data_generator.py first.")
        return

    # 2. Engineer
    df = engineer_features(df)
    
    # 3. Segmentation
    cust_segments, segment_profiles = perform_customer_segmentation(df)
    
    # 4. Predict
    model, feature_imp = perform_demand_prediction(df)
    
    # 5. Trend
    daily_rev = analyze_trends(df)
    
    # 6. Additional Visualizations
    
    # Feature Importance Plot
    plt.figure(figsize=(8, 5))
    feature_imp.plot(kind='bar', color='teal')
    plt.title('Feature Importance for Product Demand')
    plt.ylabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Saved feature importance plot to 'feature_importance.png'")
    
    # Segment Scatter Plot (Spend vs Units) - simplified 2D view
    plt.figure(figsize=(10, 6))
    for segment in cust_segments['segment'].unique():
        subset = cust_segments[cust_segments['segment'] == segment]
        plt.scatter(subset['total_spend'], subset['total_units'], label=f'Segment {segment}', alpha=0.6)
    plt.title('Customer Segments: Spend vs Volume')
    plt.xlabel('Total Spend ($)')
    plt.ylabel('Total Units Bought')
    plt.legend()
    plt.grid(True)
    plt.savefig('customer_segments.png')
    print("Saved segmentation plot to 'customer_segments.png'")

    print("\n--- Market Analysis Complete ---")
    print("Business Insights:")
    print("1. Segmentation identified groups with distinct spending and discount sensitivity.")
    print(f"2. Demand for flagship product is driven primarily by: {feature_imp.index[0]}.")
    print("3. Seasonality impact visible in trend charts.")

if __name__ == "__main__":
    main()
