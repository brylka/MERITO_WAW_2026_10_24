# Ensemble Learning – LightGBM i porównanie metod

**Bartosz Bryniarski** · 2025

---

## Wprowadzenie

W poprzednich materiałach poznaliśmy dwa potężne algorytmy ensemble:

- **Random Forest** - bagging, równoległe trenowanie wielu drzew
- **XGBoost** - boosting, sekwencyjne poprawianie błędów

Teraz poznamy **LightGBM** - kolejną implementację gradient boostingu, która zyskała ogromną popularność dzięki swojej szybkości i efektywności. Na końcu porównamy wszystkie trzy metody.

## 1. LightGBM - LIGHT GRADIENT BOOSTING MACHINE

**Czym jest LightGBM?**

**LightGBM** (Light Gradient Boosting Machine) to biblioteka gradient boostingu stworzona przez Microsoft w 2017 roku. Została zaprojektowana z myślą o:

- **Szybkości** - znacznie szybsza niż XGBoost na dużych zbiorach
- **Efektywności pamięciowej** - zużywa mniej RAM
- **Dokładności** - porównywalna lub lepsza niż XGBoost

**Co wyróżnia LightGBM?**

LightGBM wprowadza dwie kluczowe innowacje:

**1. Gradient-based One-Side Sampling (GOSS):**

- Zamiast używać wszystkich próbek, koncentruje się na tych z dużym gradientem (dużym błędem)
- Próbki z małym gradientem są losowo próbkowane
- Efekt: szybsze trenowanie bez utraty dokładności

**2. Exclusive Feature Bundling (EFB):**

- Grupuje wzajemnie wykluczające się cechy (rzadko występujące razem)
- Redukuje liczbę cech bez utraty informacji
- Szczególnie skuteczne dla danych rzadkich (sparse)

**Sposób budowy drzewa - Leaf-wise vs Level-wise**

To kluczowa różnica między LightGBM a XGBoost:

```text
LEVEL-WISE (XGBoost):
Rozwija drzewo poziom po poziomie

Poziom 1:        [    Root    ]
                 /            \
Poziom 2:    [Node]          [Node]
             /    \          /    \
Poziom 3: [L]    [L]        [L]    [L]

LEAF-WISE (LightGBM):
Rozwija liść z największą stratą

         [    Root    ]
         /            \
     [Node]          [Liść]    ← ten liść ma małą stratę, zostaw
     /    \
 [Node]  [Liść]                ← rozwijaj ten węzeł (duża strata)
 /    \
[L]  [L]
```

**Leaf-wise:**

- Szybciej redukuje stratę
- Tworzy głębsze, asymetryczne drzewa
- Większe ryzyko overfittingu (wymaga kontroli num_leaves)

**Instalacja LightGBM**

```python
# W terminalu:
# pip install lightgbm

# Sprawdzenie instalacji:
import lightgbm as lgb
print(f"LightGBM version: {lgb.__version__}")
```

## 2. PODSTAWOWA IMPLEMENTACJA - ZBIÓR IRIS

**Pierwszy model LightGBM**

```python
import lightgbm as lgb
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# 1. WCZYTANIE DANYCH
iris = load_iris()
X, y = pd.DataFrame(iris.data, columns=iris.feature_names), iris.target

# 2. PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. UTWORZENIE I TRENOWANIE MODELU LightGBM
lgb_classifier = lgb.LGBMClassifier(
    n_estimators=100,        # liczba drzew
    num_leaves=31,           # max liczba liści w drzewie (kluczowy parametr!)
    max_depth=-1,            # -1 = bez limitu (kontrolowane przez num_leaves)
    learning_rate=0.1,       # tempo uczenia
    random_state=42,
    n_jobs=-1,
    verbose=-1               # wyłącz komunikaty
)

lgb_classifier.fit(X_train, y_train)

# 4. PREDYKCJA I EWALUACJA
y_pred = lgb_classifier.predict(X_test)

print("LightGBM - ZBIÓR IRIS")
print("=" * 50)
print(f"Dokładność treningowa: {lgb_classifier.score(X_train, y_train):.4f}")
print(f"Dokładność testowa:    {accuracy_score(y_test, y_pred):.4f}")

# Cross-validation
cv_scores = cross_val_score(lgb_classifier, X, y, cv=10)
print(f"\nCross-validation (10-fold):")
print(f"Średnia: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Raport klasyfikacji
print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
```

**Kluczowe parametry LGBMClassifier**

| **Parametr**      | **Opis**            | **Domyślnie**   | **Wskazówki**                                    |
|-------------------|---------------------|-----------------|--------------------------------------------------|
| n_estimators      | Liczba drzew        | 100             | 100-1000                                         |
| num_leaves        | Max liczba liści    | 31              | **Kluczowy!** 20-100, niższe = mniej overfitting |
| max_depth         | Max głębokość       | -1 (bez limitu) | Używaj num_leaves zamiast tego                   |
| learning_rate     | Tempo uczenia       | 0.1             | 0.01-0.3                                         |
| min_child_samples | Min próbek w liściu | 20              | Wyższe = mniej overfitting                       |
| subsample         | % próbek na drzewo  | 1.0             | 0.5-1.0                                          |
| colsample_bytree  | % cech na drzewo    | 1.0             | 0.5-1.0                                          |
| reg_alpha         | Regularyzacja L1    | 0               | 0-10                                             |
| reg_lambda        | Regularyzacja L2    | 0               | 0-10                                             |

**Ważne: num_leaves vs max_depth**

W LightGBM **num_leaves** jest ważniejszy niż max_depth:

- num_leaves = 2^max_depth dla pełnego drzewa
- Ale leaf-wise nie tworzy pełnych drzew!
- **Zasada**: num_leaves < 2^max_depth aby uniknąć overfittingu
- Przykład: dla max_depth=7, ustaw num_leaves ≤ 70-100 (nie 128)

## 3. PORÓWNANIE TRZECH METOD - IRIS

**Kod porównawczy**

```python
import lightgbm as lgb
import xgboost as xgb
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
import time
import numpy as np

# Wczytanie danych
iris = load_iris()
X, y = pd.DataFrame(iris.data, columns=iris.feature_names), iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modele do porównania
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                                  random_state=42, n_jobs=-1, verbosity=0),
    'LightGBM': lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31,
                                    random_state=42, n_jobs=-1, verbose=-1)
}

print("PORÓWNANIE MODELI ENSEMBLE - IRIS")
print("=" * 80)
print(f"{'Model':<20} {'Train Acc':<12} {'Test Acc':<12} {'CV Mean':<12} {'CV Std':<10} {'Czas [s]':<10}")
print("-" * 80)

results = {}
times = {}

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X, y, cv=10)
    
    results[name] = cv_scores
    times[name] = train_time
    
    print(f"{name:<20} {train_acc:<12.4f} {test_acc:<12.4f} {cv_scores.mean():<12.4f} {cv_scores.std():<10.4f} {train_time:<10.4f}")
```

**Obserwacje dla małego zbioru (Iris):**

- Wszystkie metody osiągają podobną dokładność (~95-97%)
- LightGBM może być nawet wolniejszy na małych danych (overhead inicjalizacji)
- Prawdziwe różnice ujawniają się na większych zbiorach

## 4. PORÓWNANIE NA ZBIORZE DIGITS

**Pełna analiza porównawcza**

```python
import lightgbm as lgb
import xgboost as xgb
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import time

# 1. WCZYTANIE DANYCH
digits = load_digits()
X, y = pd.DataFrame(digits.data, columns=digits.feature_names), digits.target

print("ZBIÓR DIGITS")
print("-" * 40)
print(f"Liczba próbek: {X.shape[0]}")
print(f"Liczba cech:   {X.shape[1]}")
print(f"Liczba klas:   {len(np.unique(y))}")

# 2. PODZIAŁ DANYCH
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. DEFINICJA MODELI
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest (100)': RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    'Random Forest (200)': RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    'XGBoost (100)': xgb.XGBClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=6,
        random_state=42, n_jobs=-1, verbosity=0
    ),
    'XGBoost (200)': xgb.XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        random_state=42, n_jobs=-1, verbosity=0
    ),
    'LightGBM (100)': lgb.LGBMClassifier(
        n_estimators=100, learning_rate=0.1, num_leaves=31,
        random_state=42, n_jobs=-1, verbose=-1
    ),
    'LightGBM (200)': lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.05, num_leaves=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
}

# 4. TRENOWANIE I EWALUACJA
print("\n" + "=" * 90)
print("PORÓWNANIE MODELI - DIGITS")
print("=" * 90)
print(f"{'Model':<25} {'Train Acc':<12} {'Test Acc':<12} {'CV Mean':<12} {'CV Std':<10} {'Czas [s]':<10}")
print("-" * 90)

results = {}
times = {}
trained_models = {}

for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X, y, cv=5)
    
    results[name] = cv_scores
    times[name] = train_time
    trained_models[name] = model
    
    print(f"{name:<25} {train_acc:<12.4f} {test_acc:<12.4f} {cv_scores.mean():<12.4f} {cv_scores.std():<10.4f} {train_time:<10.4f}")

# 5. WIZUALIZACJA - BOXPLOT DOKŁADNOŚCI
plt.figure(figsize=(14, 6))
plt.boxplot(results.values(), tick_labels=results.keys())
plt.ylabel('Dokładność')
plt.title('Porównanie modeli ensemble - zbiór digits (5-fold CV)')
plt.xticks(rotation=30, ha='right')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

# 6. WIZUALIZACJA - CZAS TRENINGU
plt.figure(figsize=(12, 5))
colors = ['gray', 'forestgreen', 'forestgreen', 'steelblue', 'steelblue', 'darkorange', 'darkorange']
plt.bar(times.keys(), times.values(), color=colors)
plt.ylabel('Czas treningu [s]')
plt.title('Czas treningu modeli')
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()

# 7. PODSUMOWANIE
print("\n" + "=" * 50)
print("RANKING WG ŚREDNIEJ DOKŁADNOŚCI CV")
print("=" * 50)
ranking = sorted(results.items(), key=lambda x: x[1].mean(), reverse=True)
for i, (name, scores) in enumerate(ranking, 1):
    print(f"{i}. {name:<25} {scores.mean():.4f}")
```

## 5. EARLY STOPPING W LightGBM

**Implementacja**

```python
import lightgbm as lgb
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Wczytanie danych
digits = load_digits()
X, y = pd.DataFrame(digits.data, columns=digits.feature_names), digits.target

# Podział: train, validation, test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

print(f"Zbiór treningowy:   {X_train.shape[0]} próbek")
print(f"Zbiór walidacyjny:  {X_val.shape[0]} próbek")
print(f"Zbiór testowy:      {X_test.shape[0]} próbek")

# Model z early stopping
lgb_model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.1,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

# Trenowanie z callbacks
lgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    eval_names=['train', 'valid'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=20),
        lgb.log_evaluation(period=0)  # wyłącz logowanie
    ]
)

# Wyniki
print(f"\nLiczba użytych drzew: {lgb_model.best_iteration_} (z max 500)")
print(f"Najlepszy wynik walidacyjny: {lgb_model.best_score_['valid']['multi_logloss']:.4f}")
print(f"\nDokładność na zbiorze testowym: {lgb_model.score(X_test, y_test):.4f}")

# Wizualizacja krzywej uczenia
results = lgb_model.evals_result_

plt.figure(figsize=(10, 6))
plt.plot(results['train']['multi_logloss'], label='Treningowy')
plt.plot(results['valid']['multi_logloss'], label='Walidacyjny')
plt.axvline(x=lgb_model.best_iteration_, color='red', linestyle='--', 
            label=f'Early stop ({lgb_model.best_iteration_})')
plt.xlabel('Liczba drzew (iteracji)')
plt.ylabel('Log Loss')
plt.title('LightGBM - Krzywa uczenia z Early Stopping')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
```

## 6. WAŻNOŚĆ CECH - PORÓWNANIE METOD

**Wizualizacja dla trzech algorytmów**

```python
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Trenowanie modeli
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)

rf_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)
lgb_model.fit(X_train, y_train)

# Wizualizacja ważności jako mapy pikseli
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Random Forest
im1 = axes[0].imshow(rf_model.feature_importances_.reshape(8, 8), cmap='hot')
axes[0].set_title(f'Random Forest\n(acc: {rf_model.score(X_test, y_test):.4f})')
axes[0].set_xlabel('Pozycja X')
axes[0].set_ylabel('Pozycja Y')
plt.colorbar(im1, ax=axes[0], fraction=0.046)

# XGBoost
im2 = axes[1].imshow(xgb_model.feature_importances_.reshape(8, 8), cmap='hot')
axes[1].set_title(f'XGBoost\n(acc: {xgb_model.score(X_test, y_test):.4f})')
axes[1].set_xlabel('Pozycja X')
axes[1].set_ylabel('Pozycja Y')
plt.colorbar(im2, ax=axes[1], fraction=0.046)

# LightGBM
im3 = axes[2].imshow(lgb_model.feature_importances_.reshape(8, 8), cmap='hot')
axes[2].set_title(f'LightGBM\n(acc: {lgb_model.score(X_test, y_test):.4f})')
axes[2].set_xlabel('Pozycja X')
axes[2].set_ylabel('Pozycja Y')
plt.colorbar(im3, ax=axes[2], fraction=0.046)

plt.suptitle('Porównanie ważności cech (pikseli) - zbiór digits', fontsize=14)
plt.tight_layout()
plt.show()

# Korelacja między ważnościami
from scipy.stats import spearmanr

rf_imp = rf_model.feature_importances_
xgb_imp = xgb_model.feature_importances_
lgb_imp = lgb_model.feature_importances_

print("\nKorelacja Spearmana między ważnościami cech:")
print(f"RF vs XGBoost:  {spearmanr(rf_imp, xgb_imp)[0]:.4f}")
print(f"RF vs LightGBM: {spearmanr(rf_imp, lgb_imp)[0]:.4f}")
print(f"XGBoost vs LightGBM: {spearmanr(xgb_imp, lgb_imp)[0]:.4f}")
```

**Obserwacje:**

- Wszystkie metody identyfikują środkowe piksele jako najważniejsze
- Korelacja między metodami jest zazwyczaj wysoka (0.7-0.9)
- Drobne różnice wynikają z różnych sposobów obliczania ważności

## 7. STROJENIE HIPERPARAMETRÓW LightGBM

**GridSearchCV**

```python
from sklearn.model_selection import GridSearchCV
import lightgbm as lgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Siatka parametrów
param_grid = {
    'n_estimators': [50, 100, 200],
    'num_leaves': [15, 31, 50],
    'learning_rate': [0.01, 0.1, 0.2],
    'min_child_samples': [10, 20, 30]
}

# Bazowy model
lgb_base = lgb.LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1)

# Grid Search
grid_search = GridSearchCV(
    estimator=lgb_base,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("Rozpoczynam przeszukiwanie siatki parametrów...")
grid_search.fit(X_train, y_train)

# Wyniki
print("\n" + "=" * 60)
print("WYNIKI GRID SEARCH - LightGBM")
print("=" * 60)
print(f"\nNajlepsze parametry:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")
print(f"\nNajlepsza dokładność CV: {grid_search.best_score_:.4f}")
print(f"Dokładność na zbiorze testowym: {grid_search.best_estimator_.score(X_test, y_test):.4f}")
```

**Optuna - zaawansowana optymalizacja (bonus)**

```python
# pip install optuna

import optuna
import lightgbm as lgb
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score, train_test_split
import warnings
warnings.filterwarnings('ignore')

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target

def objective(trial):
    """Funkcja celu dla Optuna"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'num_leaves': trial.suggest_int('num_leaves', 10, 100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }
    
    model = lgb.LGBMClassifier(**params)
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    return scores.mean()

# Optymalizacja
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50, show_progress_bar=True)

print("\n" + "=" * 60)
print("WYNIKI OPTUNA - LightGBM")
print("=" * 60)
print(f"\nNajlepsza dokładność CV: {study.best_value:.4f}")
print(f"\nNajlepsze parametry:")
for param, value in study.best_params.items():
    if isinstance(value, float):
        print(f"   {param}: {value:.6f}")
    else:
        print(f"   {param}: {value}")
```

## 8. WYDAJNOŚĆ NA DUŻYCH ZBIORACH - SYMULACJA

**Test szybkości**

```python
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import time
import matplotlib.pyplot as plt
import numpy as np

# Generowanie zbiorów o różnych rozmiarach
sizes = [1000, 5000, 10000, 25000, 50000]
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
```

**Typowe obserwacje:**

- LightGBM jest 2-5x szybszy niż XGBoost na dużych zbiorach
- Random Forest może być szybszy na małych zbiorach (równoległość)
- Różnice rosną wraz z rozmiarem danych

## 9. KOMPLEKSOWE PORÓWNANIE - WIELE ZBIORÓW DANYCH

**Benchmark na różnych zbiorach**

```python
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris, load_digits, load_wine, load_breast_cancer
from sklearn.model_selection import cross_val_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Zbiory danych
datasets = {
    'Iris': load_iris(),
    'Digits': load_digits(),
    'Wine': load_wine(),
    'Breast Cancer': load_breast_cancer()
}

# Modele
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0),
    'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
}

# Benchmark
results = []

print("BENCHMARK NA RÓŻNYCH ZBIORACH DANYCH")
print("=" * 80)

for dataset_name, dataset in datasets.items():
    X, y = dataset.data, dataset.target
    print(f"\n{dataset_name}: {X.shape[0]} próbek, {X.shape[1]} cech, {len(np.unique(y))} klas")
    print("-" * 60)
    
    for model_name, model in models.items():
        # Nowa instancja modelu (aby uniknąć problemu z już wytrenowanym)
        if model_name == 'Random Forest':
            m = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        elif model_name == 'XGBoost':
            m = xgb.XGBClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=0)
        else:
            m = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
        
        cv_scores = cross_val_score(m, X, y, cv=5)
        results.append({
            'Dataset': dataset_name,
            'Model': model_name,
            'Mean Accuracy': cv_scores.mean(),
            'Std': cv_scores.std()
        })
        print(f"   {model_name:<20}: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Tabela wyników
df_results = pd.DataFrame(results)
pivot_table = df_results.pivot(index='Dataset', columns='Model', values='Mean Accuracy')

print("\n" + "=" * 60)
print("TABELA PODSUMOWUJĄCA (średnia dokładność CV)")
print("=" * 60)
print(pivot_table.round(4).to_string())

# Wizualizacja
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(datasets))
width = 0.25

for i, model_name in enumerate(models.keys()):
    model_results = df_results[df_results['Model'] == model_name]['Mean Accuracy'].values
    ax.bar(x + i*width, model_results, width, label=model_name)

ax.set_ylabel('Dokładność (CV)')
ax.set_title('Porównanie modeli na różnych zbiorach danych')
ax.set_xticks(x + width)
ax.set_xticklabels(datasets.keys())
ax.legend()
ax.grid(True, axis='y')
plt.tight_layout()
plt.show()

# Który model wygrywa najczęściej?
print("\n" + "=" * 50)
print("KTÓRY MODEL WYGRYWA NA KAŻDYM ZBIORZE?")
print("=" * 50)
for dataset_name in datasets.keys():
    subset = df_results[df_results['Dataset'] == dataset_name]
    winner = subset.loc[subset['Mean Accuracy'].idxmax(), 'Model']
    score = subset['Mean Accuracy'].max()
    print(f"{dataset_name}: {winner} ({score:.4f})")
```

## 10. PODSUMOWANIE - KIEDY WYBRAĆ KTÓRY ALGORYTM?

**Tabela decyzyjna**

| **Scenariusz**               | **Rekomendacja**  | **Dlaczego?**                            |
|------------------------------|-------------------|------------------------------------------|
| Szybki prototyp              | Random Forest     | Działa "out of the box", mało parametrów |
| Maksymalna dokładność        | XGBoost/LightGBM  | Lepsze wyniki przy dobrym strojeniu      |
| Bardzo duży zbiór            | LightGBM          | Najszybszy, efektywny pamięciowo         |
| Brakujące dane               | XGBoost/LightGBM  | Natywna obsługa NaN                      |
| Interpretacja modelu         | Random Forest     | Prostsza analiza ważności cech           |
| Konkurs Kaggle               | LightGBM/XGBoost  | Standardowe narzędzia zwycięzców         |
| Produkcja (szybka predykcja) | Wszystkie podobne | Predykcja jest szybka we wszystkich      |
| Mały zbiór (<1000)          | Random Forest     | Boosting może się przeuczyć              |

**Porównanie cech**

| **Aspekt**             | **Random Forest** | **XGBoost**   | **LightGBM** |
|------------------------|-------------------|---------------|--------------|
| **Typ ensemble**       | Bagging           | Boosting      | Boosting     |
| **Budowa drzewa**      | Level-wise        | Level-wise    | Leaf-wise    |
| **Szybkość treningu**  | Średnia           | Wolna         | Szybka       |
| **Użycie pamięci**     | Wysokie           | Średnie       | Niskie       |
| **Obsługa NaN**        | Nie               | Tak           | Tak          |
| **Łatwość użycia**     | Łatwy             | Średni        | Średni       |
| **Ryzyko overfitting** | Niskie            | Średnie       | Wyższe       |
| **Kluczowy parametr**  | n_estimators      | learning_rate | num_leaves   |

**Praktyczny przepis na sukces**

1. **Zacznij od Random Forest** z domyślnymi parametrami
2. **Jeśli potrzebujesz lepszych wyników** → spróbuj XGBoost lub LightGBM
3. **Użyj early stopping** aby uniknąć overfittingu
4. **Strój hiperparametry** używając GridSearchCV lub Optuna
5. **Porównaj wyniki** na cross-validation, nie tylko na zbiorze testowym

## ZADANIA PRAKTYCZNE

**Zadanie 1: Porównanie na własnym zbiorze**

Wybierz zbiór danych (np. z UCI Machine Learning Repository lub Kaggle) i:

- Porównaj wszystkie trzy metody (RF, XGBoost, LightGBM)
- Zmierz czas treningu i dokładność
- Który algorytm jest najlepszy dla tego zbioru?

**Zadanie 2: Optymalizacja num_leaves**

Dla LightGBM na zbiorze digits:

- Przetestuj num_leaves: 10, 20, 31, 50, 70, 100, 150
- Narysuj wykres dokładności vs num_leaves
- Jaka wartość jest optymalna? Dlaczego?

**Zadanie 3: Early Stopping - porównanie**

Zaimplementuj early stopping dla XGBoost i LightGBM:

- Użyj tego samego zbioru walidacyjnego
- Porównaj, ile drzew potrzebuje każdy algorytm
- Który szybciej się uczy?

**Zadanie 4: Wpływ rozmiaru danych**

Wygeneruj zbiory danych o rozmiarach: 500, 2000, 10000, 50000:

- Zmierz czas treningu każdego algorytmu
- Narysuj wykres czasu vs rozmiar
- Od jakiego rozmiaru LightGBM jest wyraźnie szybszy?

**Zadanie 5: Analiza ważności cech**

Dla zbioru breast_cancer:

- Porównaj ważność cech z trzech algorytmów
- Oblicz korelację między ważnościami
- Które cechy są najważniejsze według wszystkich metod?

**Zadanie 6: Strojenie wszystkich modeli**

Dla zbioru digits użyj GridSearchCV lub RandomizedSearchCV:

- Znajdź optymalne parametry dla każdego algorytmu
- Porównaj wyniki po strojeniu
- Ile wynosi poprawa względem domyślnych parametrów?

**Zadanie 7 (zaawansowane): Stacking**

Połącz wszystkie trzy modele w ensemble drugiego poziomu (stacking):

- Użyj predykcji z RF, XGBoost, LightGBM jako cech
- Wytrenuj meta-model (np. regresję logistyczną)
- Czy stacking daje lepsze wyniki niż pojedyncze modele?

## SŁOWNICZEK POJĘĆ

| **Termin**     | **Definicja**                                                                          |
|----------------|----------------------------------------------------------------------------------------|
| **LightGBM**   | Light Gradient Boosting Machine - szybka implementacja gradient boostingu od Microsoft |
| **Leaf-wise**  | Strategia budowy drzewa rozwijająca liść z największą stratą                           |
| **Level-wise** | Strategia budowy drzewa rozwijająca wszystkie węzły na danym poziomie                  |
| **GOSS**       | Gradient-based One-Side Sampling - technika próbkowania w LightGBM                     |
| **EFB**        | Exclusive Feature Bundling - technika grupowania cech w LightGBM                       |
| **num_leaves** | Maksymalna liczba liści w drzewie - kluczowy parametr LightGBM                         |
| **Stacking**   | Technika ensemble łącząca predykcje wielu modeli jako cechy dla meta-modelu            |
| **Optuna**     | Biblioteka do automatycznej optymalizacji hiperparametrów                              |
