import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("dataset.csv")

print("Jumlah data awal:", len(df))

# ==================================================
# 2. DATA CLEANING
# ==================================================

# Ganti ? menjadi NaN
df = df.replace("?", np.nan)

# Hapus data yang memiliki nilai kosong
df = df.dropna()

print("Jumlah data setelah cleaning:", len(df))

# Ubah semua kolom menjadi float
df = df.astype(float)

# ==================================================
# 3. MENENTUKAN FITUR DAN TARGET
# ==================================================

X = df.drop("mpg", axis=1).values

y = df["mpg"].values

# ==================================================
# 4. NORMALISASI FITUR
# ==================================================

X_mean = np.mean(X, axis=0)
X_std = np.std(X, axis=0)

X = (X - X_mean) / X_std

# ==================================================
# 5. TRAIN TEST SPLIT (80 : 20)
# ==================================================

split_index = int(len(X) * 0.8)

X_train = X[:split_index]
y_train = y[:split_index]

X_test = X[split_index:]
y_test = y[split_index:]

# ==================================================
# 6. INISIALISASI PARAMETER
# ==================================================

n_features = X_train.shape[1]

weights = np.zeros(n_features)

bias = 0

learning_rate = 0.01

epochs = 3000

loss_history = []

# ==================================================
# 7. TRAINING LINEAR REGRESSION
# ==================================================

for epoch in range(epochs):

    # Prediksi
    y_pred = np.dot(X_train, weights) + bias

    # Error
    error = y_pred - y_train

    # MSE Loss
    loss = np.mean(error ** 2)

    loss_history.append(loss)

    # Gradient
    dw = (2 / len(X_train)) * np.dot(X_train.T, error)

    db = (2 / len(X_train)) * np.sum(error)

    # Update parameter
    weights = weights - learning_rate * dw

    bias = bias - learning_rate * db

# ==================================================
# 8. TESTING
# ==================================================

y_pred_test = np.dot(X_test, weights) + bias

# ==================================================
# 9. VALIDASI
# ==================================================

mae = np.mean(np.abs(y_test - y_pred_test))

mse = np.mean((y_test - y_pred_test) ** 2)

rmse = np.sqrt(mse)

print("\n===== HASIL EVALUASI =====")

print("MAE  :", round(mae, 4))
print("MSE  :", round(mse, 4))
print("RMSE :", round(rmse, 4))

# ==================================================
# 10. MENAMPILKAN PERSAMAAN REGRESI
# ==================================================

print("\n===== WEIGHT =====")

fitur = df.drop("mpg", axis=1).columns

for i in range(len(weights)):
    print(f"{fitur[i]} : {weights[i]:.4f}")

print("Bias :", round(bias, 4))

# ==================================================
# 11. GRAFIK LOSS
# ==================================================

plt.figure(figsize=(8,5))

plt.plot(loss_history)

plt.title("Loss Curve")

plt.xlabel("Epoch")

plt.ylabel("MSE Loss")

plt.grid(True)

plt.show()

# ==================================================
# 12. GRAFIK ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred_test)

plt.xlabel("Actual MPG")

plt.ylabel("Predicted MPG")

plt.title("Actual vs Predicted")

plt.grid(True)

plt.show()

# ==================================================
# 13. GRAFIK GARIS IDEAL
# ==================================================

plt.figure(figsize=(8,5))

plt.scatter(y_test, y_pred_test)

minimum = min(min(y_test), min(y_pred_test))

maximum = max(max(y_test), max(y_pred_test))

plt.plot(
    [minimum, maximum],
    [minimum, maximum]
)

plt.xlabel("Actual MPG")

plt.ylabel("Predicted MPG")

plt.title("Prediction Accuracy")

plt.grid(True)

plt.show()