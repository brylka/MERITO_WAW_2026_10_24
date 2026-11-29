import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import time
import matplotlib.pyplot as plt
import numpy as np

# Generowanie zbiorów o różnych rozmiarach
sizes = [1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000]
n_features = 50
n_classes = 5

results = {
    'Random Forest': [],
    'XGBoost': [],
    'LightGBM': []
}

print("TEST WYDAJNOŚCI - CZAS TRENINGU")
print("=" * 70)
print(f"{'Rozmiar':<12} {'Random Forest':<18} {'XGBoost':<18} {'LightGBM':<18}")
print("-" * 70)

for size in sizes:
    # Generowanie danych
    X, y = make_classification(
        n_samples=size,
        n_features=n_features,
        n_informative=30,
        n_classes=n_classes,
        random_state=42
    )

    times_row = []

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    start = time.time()
    rf.fit(X, y)
    rf_time = time.time() - start
    results['Random Forest'].append(rf_time)

    # XGBoost
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
    start = time.time()
    xgb_model.fit(X, y)
    xgb_time = time.time() - start
    results['XGBoost'].append(xgb_time)

    # LightGBM
    lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    start = time.time()
    lgb_model.fit(X, y)
    lgb_time = time.time() - start
    results['LightGBM'].append(lgb_time)

    print(f"{size:<12} {rf_time:<18.4f} {xgb_time:<18.4f} {lgb_time:<18.4f}")

# Wizualizacja
plt.figure(figsize=(12, 6))
plt.plot(sizes, results['Random Forest'], 'o-', label='Random Forest', linewidth=2, markersize=8)
plt.plot(sizes, results['XGBoost'], 's-', label='XGBoost', linewidth=2, markersize=8)
plt.plot(sizes, results['LightGBM'], '^-', label='LightGBM', linewidth=2, markersize=8)
plt.xlabel('Liczba próbek')
plt.ylabel('Czas treningu [s]')
plt.title('Porównanie czasu treningu vs rozmiar zbioru')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Przyspieszenie względem XGBoost
print("\n" + "=" * 50)
print("PRZYSPIESZENIE LightGBM vs XGBoost")
print("=" * 50)
for i, size in enumerate(sizes):
    speedup = results['XGBoost'][i] / results['LightGBM'][i]
    print(f"Rozmiar {size}: LightGBM {speedup:.2f}x szybszy")