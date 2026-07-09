import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import pickle

# 1. Load Data
print("Loading data...")
try:
    df = pd.read_csv('business_data.csv')
except FileNotFoundError:
    print("Error: business_data.csv not found. Please run generate_data.py first.")
    exit()

# Handle missing values (if any)
df = df.dropna()

# 2. Split Features and Target
X = df[['Marketing_Spend', 'R&D_Spend', 'Administration']]
y = df['Profit']

# 3. Train/Test Split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Scaling
print("Applying Standard Scaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Saved scaler to scaler.pkl")

# 5. Train Random Forest Model
print("Training Random Forest Regressor...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = rf_model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Model Evaluation -> MSE: {mse:.2f}, R2 Score: {r2:.4f}")

# 6. Save Model
with open('rf_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("Saved Random Forest model to rf_model.pkl")
