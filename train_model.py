import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# STEP 1: Load and Clean Raw Data
# ==========================================
df = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values=["?"],
    low_memory=False
)

df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S"
)
df = df.drop(columns=["Date", "Time"]).set_index("Datetime").sort_index()
df = df.astype(float).ffill().bfill()

# Beginner slice: 200,000 rows (~4.5 months) for fast testing
df = df.iloc[:200000]
print("Step 1 Done - Clean data shape:", df.shape)

# ==========================================
# STEP 2: Feature Engineering
# ==========================================
df["minute"] = df.index.minute
df["hour"] = df.index.hour
df["day"] = df.index.day
df["month"] = df.index.month

feature_cols = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "hour",
    "day",
    "month"
]

data = df[feature_cols].copy()
target_col_idx = 0
print("Step 2 Done - Features ready:", len(feature_cols))

# ==========================================
# STEP 3: Chronological Split & Normalization
# ==========================================
n = len(data)
train_end = int(n * 0.7)
val_end = int(n * 0.8)

train_raw = data.iloc[:train_end].values
val_raw   = data.iloc[train_end:val_end].values
test_raw  = data.iloc[val_end:].values

scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_raw)
val_scaled   = scaler.transform(val_raw)
test_scaled  = scaler.transform(test_raw)
print("Step 3 Done - Data scaled (0 to 1)")

# ==========================================
# STEP 4: Sliding Time Windows (60 mins -> next min)
# ==========================================
def create_windows(dataset, window_size=60, target_idx=0):
    X, y = [], []
    for i in range(len(dataset) - window_size):
        X.append(dataset[i : i + window_size])
        y.append(dataset[i + window_size, target_idx])
    return np.array(X), np.array(y)

WINDOW_SIZE = 60
X_train, y_train = create_windows(train_scaled, WINDOW_SIZE, target_col_idx)
X_val,   y_val   = create_windows(val_scaled,   WINDOW_SIZE, target_col_idx)
X_test,  y_test  = create_windows(test_scaled,  WINDOW_SIZE, target_col_idx)
print("Step 4 Done - X_train shape:", X_train.shape)

# ==========================================
# STEP 5: Build CNN-BiLSTM-SA Model
# ==========================================
def build_cnn_bilstm_sa(input_shape=(60, 10)):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(filters=64, kernel_size=2, strides=1, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(pool_size=2, strides=2)(x)

    x = layers.Conv1D(filters=64, kernel_size=2, strides=1, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2)(x)

    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)

    attn_out = layers.MultiHeadAttention(num_heads=2, key_dim=64)(x, x)
    x = layers.Add()([x, attn_out])
    x = layers.LayerNormalization()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(32, activation="relu")(x)
    outputs = layers.Dense(1, activation="linear")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CNN_BiLSTM_SA")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    return model

model = build_cnn_bilstm_sa(input_shape=(WINDOW_SIZE, len(feature_cols)))
print("Step 5 Done - Model built")

# ==========================================
# STEP 6: Train the Model
# ==========================================
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=128,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# STEP 7: Evaluate in kW & Plot Results
# ==========================================
y_pred_scaled = model.predict(X_test).flatten()

def inverse_target(scaled_values, scaler, n_features, target_idx=0):
    dummy = np.zeros((len(scaled_values), n_features))
    dummy[:, target_idx] = scaled_values
    return scaler.inverse_transform(dummy)[:, target_idx]

y_test_kw = inverse_target(y_test, scaler, len(feature_cols), target_col_idx)
y_pred_kw = inverse_target(y_pred_scaled, scaler, len(feature_cols), target_col_idx)

rmse = np.sqrt(mean_squared_error(y_test_kw, y_pred_kw))
mae  = mean_absolute_error(y_test_kw, y_pred_kw)
r2   = r2_score(y_test_kw, y_pred_kw)

print("\n--- Final Test Results ---")
print(f"Test RMSE : {rmse:.4f} kW")
print(f"Test MAE  : {mae:.4f} kW")
print(f"Test R²   : {r2:.4f}")

plt.figure(figsize=(12, 4))
plt.plot(y_test_kw[:300], label="Actual Power (kW)", linewidth=1.5)
plt.plot(y_pred_kw[:300], label="Predicted Power (kW)", linestyle="--", linewidth=1.5)
plt.title("CNN-BiLSTM-SA: Actual vs. Predicted Residential Electricity Usage")
plt.xlabel("Time (Minutes)")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.tight_layout()
plt.show()