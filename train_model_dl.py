import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
import os

# Suppress TensorFlow logs for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# 1. Load Data
print("Loading data...")
try:
    df = pd.read_csv('business_data.csv')
except FileNotFoundError:
    print("Error: business_data.csv not found. Please run generate_data.py first.")
    exit()

# Handle missing values
df = df.dropna()

# 2. Split Features and Target
X = df[['Marketing_Spend', 'R&D_Spend', 'Administration']]
y = df['Profit']

# 3. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature Scaling (Using the previously saved scaler or creating a new one)
print("Applying Standard Scaler...")
try:
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
except FileNotFoundError:
    print("Creating new scaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

# 5. Build Deep Learning Model
print("Building Deep Learning Model...")
model = Sequential([
    Dense(64, activation='relu', input_shape=(3,)),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1) # Output layer: 1 neuron for regression (Profit)
])

# Compile Model
model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

# 6. Train Model
print("Training Model...")
history = model.fit(X_train_scaled, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=1)

# Evaluate Model
loss, mae = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"Model Evaluation -> Loss (MSE): {loss:.2f}, MAE: {mae:.2f}")

# Save training history for visualization later (optional)
with open('dl_history.pkl', 'wb') as f:
    pickle.dump(history.history, f)

# 7. Save Model
model.save('dl_model.h5')
print("Saved Deep Learning model to dl_model.h5")
