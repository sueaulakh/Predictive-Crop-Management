# Interactive Predictive Crop Management - Colab (scikit-learn)
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPRegressor
from google.colab import files

# -----------------------
# 1. Upload initial dataset to train the model
# -----------------------
uploaded = files.upload()
csv_file = list(uploaded.keys())[0]
print(f"Uploaded file: {csv_file}")

data = pd.read_csv(csv_file)
print(f"Dataset loaded with {len(data)} rows")

features = ['Temp', 'Humidity', 'LDR', 'N', 'P', 'K', 'Moisture']
targets = ['Water', 'Fertilizer', 'Sunlight']

X = data[features].values
y = data[targets].values

# -----------------------
# 2. Normalize
# -----------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# -----------------------
# 3. Train MLPRegressor
# -----------------------
model = MLPRegressor(hidden_layer_sizes=(32,16), activation='relu', solver='adam',
                     max_iter=300, random_state=42)
model.fit(X_scaled, y_scaled)
print("Model trained successfully!\n")

# -----------------------
# 4. Interactive Prediction Loop
# -----------------------
def get_input(prompt):
    while True:
        try:
            return float(input(prompt))
        except:
            print("Please enter a valid number.")

print("Enter new sensor readings to predict next-day requirements. Type 'exit' to stop.\n")

while True:
    # Collect input
    user_input = []
    for f in features:
        val = input(f"{f}: ")
        if val.lower() == 'exit':
            print("Exiting prediction loop.")
            exit()
        try:
            val = float(val)
        except:
            print("Invalid input, try again.")
            break
        user_input.append(val)
    else:
        # Normalize and predict
        row_scaled = scaler_X.transform([user_input])
        pred_scaled = model.predict(row_scaled)
        pred = scaler_y.inverse_transform(pred_scaled.reshape(1, -1))
        print(f"\nPredicted Next-Day Requirements:")
        print(f"Water (ml): {pred[0][0]:.2f}")
        print(f"Fertilizer (g): {pred[0][1]:.2f}")
        print(f"Sunlight Exposure (hours): {pred[0][2]:.2f}\n")
