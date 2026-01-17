import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# --- Configuration ---
START_DATE = datetime(2023, 1, 1)
DAYS = 365 * 2  # 2 years
PRODUCTS = [
    {"id": "P001", "cat": "Electronics", "base_price": 500, "base_demand": 50},
    {"id": "P002", "cat": "Electronics", "base_price": 1200, "base_demand": 20},
    {"id": "P003", "cat": "Clothing", "base_price": 60, "base_demand": 150},
    {"id": "P004", "cat": "Clothing", "base_price": 120, "base_demand": 100},
    {"id": "P005", "cat": "Home", "base_price": 250, "base_demand": 40},
]
REGIONS = ["North", "South", "East", "West"]
GENDERS = ["Male", "Female", "Other"]

# --- Helper Functions ---

def get_seasonality(date_obj):
    """Returns a multiplier (0.8 to 1.2) based on time of year."""
    day_of_year = date_obj.timetuple().tm_yday
    # Sine wave for simple annual seasonality (peak in mid-year for demo)
    return 1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365)

def get_trend_factor(day_index):
    """Linear growth trend over time."""
    return 1 + (day_index / DAYS) * 0.1  # 10% growth over 2 years

def generate_customer_profile():
    return {
        "id": f"C{random.randint(1000, 9999)}",
        "age": random.randint(18, 75),
        "gender": random.choice(GENDERS),
        "region": random.choice(REGIONS)
    }

# --- Data Generation ---
data = []

print(f"Generating data for {DAYS} days...")

current_date = START_DATE
for i in range(DAYS):
    season_factor = get_seasonality(current_date)
    trend_factor = get_trend_factor(i)
    
    # Intro-week variation (weekends sell more)
    weekday_factor = 1.2 if current_date.weekday() >= 5 else 0.9

    for prod in PRODUCTS:
        # Base daily transactions for this product (mean of poisson distribution)
        # Factors: Seasonality * Trend * Weekday * Random Noise
        lambda_val = prod["base_demand"] * season_factor * trend_factor * weekday_factor
        num_transactions = np.random.poisson(lambda_val)
        
        # Ensure at least some transactions happen occasionally
        if num_transactions < 0: num_transactions = 0
        
        for _ in range(num_transactions):
            # Price fluctuation (random daily variation)
            price_noise = np.random.normal(0, prod["base_price"] * 0.05)
            price = max(10, round(prod["base_price"] + price_noise, 2))
            
            # Competitor price ( correlated but slightly different)
            comp_price = round(price * np.random.uniform(0.9, 1.1), 2)
            
            # Discount (random promotion)
            discount = 0.0
            if random.random() < 0.2: # 20% chance of discount
                discount = round(random.uniform(0.05, 0.30), 2) # 5-30% off
            
            # Price elasticity effect: Higher price -> lower chance of sale/lower units?
            # Simplified: we already used price in demand? No, let's adjust units slightly.
            # Actually, transaction count was determined by demand. 
            # Let's assume 'units_sold' per transaction is mostly 1, rarely more.
            units_sold = np.random.choice([1, 2, 3], p=[0.85, 0.10, 0.05])
            
            # If discount is high, maybe units increase
            if discount > 0.15:
                 units_sold = np.random.choice([1, 2, 3, 4], p=[0.70, 0.15, 0.10, 0.05])

            final_price = round(price * (1 - discount), 2)
            revenue = round(final_price * units_sold, 2)
            
            cust = generate_customer_profile()
            
            data.append({
                "date": current_date.strftime("%Y-%m-%d"),
                "product_id": prod["id"],
                "product_category": prod["cat"],
                "price": price,
                "discount": discount,
                "units_sold": units_sold,
                "revenue": revenue,
                "customer_id": cust["id"],
                "customer_age": cust["age"],
                "customer_gender": cust["gender"],
                "customer_region": cust["region"],
                "competitor_price": comp_price
            })
            
    current_date += timedelta(days=1)

# --- DataFrame & Export ---
df = pd.DataFrame(data)
print(f"Generated {len(df)} rows.")

# Add some global noise / outliers?
# (Already inherent in the customer/price randomizations)

output_file = "market_data.csv"
df.to_csv(output_file, index=False)
print(f"Data saved to {output_file}")
