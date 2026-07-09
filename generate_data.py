import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic data for 1000 businesses
n_samples = 1000

# Features: Marketing Spend, R&D Spend, Administration
marketing_spend = np.random.uniform(10000, 500000, n_samples)
rd_spend = np.random.uniform(5000, 300000, n_samples)
administration = np.random.uniform(20000, 200000, n_samples)

# Target: Profit
# Let's assume Profit is positively correlated with Marketing and R&D, and slightly negatively or neutrally correlated with Administration
# Adding some random noise
profit = (marketing_spend * 0.4) + (rd_spend * 0.6) - (administration * 0.1) + np.random.normal(50000, 20000, n_samples)

# Create a DataFrame
df = pd.DataFrame({
    'Marketing_Spend': marketing_spend,
    'R&D_Spend': rd_spend,
    'Administration': administration,
    'Profit': profit
})

# Save to CSV
df.to_csv('business_data.csv', index=False)
print("Successfully generated business_data.csv with 1000 records.")
