# Ensemble Learning – Gradient Boosting i XGBoost

**Bartosz Bryniarski** · 2025

---

## Wprowadzenie - Bagging vs Boosting

W poprzednim materiale poznaliśmy **Random Forest**, który wykorzystuje technikę **bagging** - wiele modeli trenowanych równolegle na różnych podzbiorach danych. Teraz poznamy zupełnie inne podejście: **boosting**.

**Porównanie podejść**

| **Aspekt**      | **Bagging (Random Forest)**       | **Boosting (XGBoost)**                   |
|-----------------|-----------------------------------|------------------------------------------|
| Sposób treningu | Równoległy                        | Sekwencyjny                              |
| Idea            | Wiele niezależnych modeli głosuje | Każdy model poprawia błędy poprzedniego  |
| Wagi próbek     | Równe                             | Zmieniają się - błędne próbki ważniejsze |
| Redukcja        | Wariancji                         | Obciążenia (bias)                        |
| Ryzyko          | Mniejsze overfitting              | Większe overfitting (wymaga strojenia)   |

**Intuicja boostingu**

Wyobraź sobie naukę do egzaminu:

- **Bagging**: Uczysz się z 10 różnymi kolegami równocześnie, każdy uczy się całego materiału, potem porównujecie odpowiedzi
- **Boosting**: Uczysz się sam, ale po każdym teście próbnym skupiasz się na pytaniach, które źle odpowiedziałeś

Boosting to **uczenie się na błędach** - każdy kolejny model koncentruje się na przypadkach, które poprzednie modele źle sklasyfikowały.

## 1. IDEA GRADIENT BOOSTING

**Jak działa Gradient Boosting?**

Gradient Boosting buduje model **addytywnie** - dodaje kolejne słabe modele (zazwyczaj płytkie drzewa), które poprawiają błędy poprzedników.

**Proces krok po kroku:**

1. **Inicjalizacja** - zaczynamy od prostego modelu (np. średnia wartość)
2. **Obliczenie residuów** - sprawdzamy, gdzie model się myli (różnica między predykcją a prawdą)
3. **Trenowanie nowego drzewa** - uczymy je przewidywać residua (błędy)
4. **Aktualizacja modelu** - dodajemy nowe drzewo z odpowiednią wagą (learning rate)
5. **Powtórzenie** - wracamy do kroku 2, aż osiągniemy zadaną liczbę drzew

**Wizualizacja procesu**

```text
Model_0 (początkowy)
    │
    ▼
Predykcja_0 ──────► Błędy_0 (residua)
                        │
                        ▼
                   ┌─────────┐
                   │ Drzewo_1│ ← uczy się przewidywać Błędy_0
                   └─────────┘
                        │
                        ▼
Model_1 = Model_0 + η × Drzewo_1
    │
    ▼
Predykcja_1 ──────► Błędy_1 (mniejsze!)
                        │
                        ▼
                   ┌─────────┐
                   │ Drzewo_2│ ← uczy się przewidywać Błędy_1
                   └─────────┘
                        │
                        ▼
Model_2 = Model_1 + η × Drzewo_2
    │
    ... (powtarzaj n_estimators razy)
    │
    ▼
Model_końcowy = Σ wszystkich drzew
```

**η (eta)** to **learning rate** - kontroluje, jak dużo każde drzewo "wnosi" do modelu końcowego.

**Dlaczego "Gradient"?**

Nazwa pochodzi od faktu, że algorytm minimalizuje funkcję straty metodą **gradientu prostego**:

- Residua to tak naprawdę ujemny gradient funkcji straty
- Każde nowe drzewo "idzie" w kierunku zmniejszenia błędu
- To jak schodzenie ze wzgórza - małymi krokami w stronę minimum

## 2. XGBoost - eXtreme Gradient Boosting

**Czym jest XGBoost?**

**XGBoost** (eXtreme Gradient Boosting) to zoptymalizowana implementacja gradient boostingu, stworzona przez Tianqi Chen w 2014 roku. Szybko stała się "złotym standardem" w konkursach machine learning (Kaggle) i zastosowaniach przemysłowych.

**Co wyróżnia XGBoost?**

1. **Regularyzacja** - wbudowana ochrona przed overfittingiem (L1 i L2)
2. **Obsługa brakujących danych** - automatycznie radzi sobie z wartościami NaN
3. **Równoległość** - mimo sekwencyjnego budowania drzew, sam proces budowy drzewa jest zrównoleglony
4. **Wydajność** - zoptymalizowany kod C++ z interfejsem Python
5. **Elastyczność** - wiele funkcji straty, własne metryki ewaluacji

**Instalacja XGBoost**

```python
# W terminalu lub Jupyter:
# pip install xgboost

# Sprawdzenie instalacji:
import xgboost as xgb
print(f"XGBoost version: {xgb.__version__}")
```

## 3. PODSTAWOWA IMPLEMENTACJA - ZBIÓR IRIS

**Pierwszy model XGBoost**

```python
import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# 1. WCZYTANIE DANYCH
iris = load_iris()
X, y = iris.data, iris.target

# 2. PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. UTWORZENIE I TRENOWANIE MODELU XGBoost
xgb_classifier = xgb.XGBClassifier(
    n_estimators=100,        # liczba drzew (rund boostingu)
    max_depth=3,             # głębokość drzew (płytkie!)
    learning_rate=0.1,       # eta - tempo uczenia
    objective='multi:softmax',  # funkcja celu dla wieloklasowej klasyfikacji
    num_class=3,             # liczba klas
    random_state=42,
    n_jobs=-1,               # użyj wszystkich rdzeni
    verbosity=0              # wyłącz komunikaty
)

xgb_classifier.fit(X_train, y_train)

# 4. PREDYKCJA I EWALUACJA
y_pred = xgb_classifier.predict(X_test)

print("XGBoost - ZBIÓR IRIS")
print("=" * 50)
print(f"Dokładność treningowa: {xgb_classifier.score(X_train, y_train):.4f}")
print(f"Dokładność testowa:    {accuracy_score(y_test, y_pred):.4f}")

# Cross-validation
cv_scores = cross_val_score(xgb_classifier, X, y, cv=10)
print(f"\nCross-validation (10-fold):")
print(f"Średnia: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Raport klasyfikacji
print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))
```

**Kluczowe parametry XGBClassifier**

| **Parametr**        | **Opis**                         | **Domyślnie** | **Wskazówki**                            |
|---------------------|----------------------------------|---------------|------------------------------------------|
| n_estimators        | Liczba drzew (rund boostingu)    | 100           | 100-1000, więcej = wolniej               |
| max_depth           | Maksymalna głębokość drzewa      | 6             | 3-10, niższe = mniej overfitting         |
| learning_rate (eta) | Tempo uczenia                    | 0.3           | 0.01-0.3, niższe = więcej drzew potrzeba |
| min_child_weight    | Min. suma wag w liściu           | 1             | Wyższe = bardziej konserwatywne          |
| subsample           | Procent próbek na drzewo         | 1             | 0.5-1.0, niższe = mniej overfitting      |
| colsample_bytree    | Procent cech na drzewo           | 1             | 0.5-1.0, podobnie jak max_features w RF  |
| gamma               | Min. redukcja straty do podziału | 0             | Wyższe = mniej podziałów                 |
| reg_alpha           | Regularyzacja L1                 | 0             | Pomaga przy wielu cechach                |
| reg_lambda          | Regularyzacja L2                 | 1             | Zmniejsza overfitting                    |

**Związek między learning_rate a n_estimators**

To kluczowa zależność w boostingu:

- **Mały learning_rate** (0.01-0.05) → potrzeba **więcej drzew** → wolniejsze, ale często lepsze
- **Duży learning_rate** (0.1-0.3) → wystarczy **mniej drzew** → szybsze, ale ryzyko overfittingu

**Złota zasada**: Zacznij od learning_rate=0.1, n_estimators=100, potem dostrajaj.

## 4. PORÓWNANIE Z RANDOM FOREST

**Kod porównawczy**

```python
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
import numpy as np
import time

# Wczytanie danych
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Modele do porównania
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, 
                                  random_state=42, n_jobs=-1, verbosity=0)
}

print("PORÓWNANIE MODELI - IRIS")
print("=" * 70)
print(f"{'Model':<20} {'Train Acc':<12} {'Test Acc':<12} {'CV Mean':<12} {'CV Std':<10} {'Czas':<8}")
print("-" * 70)

for name, model in models.items():
    # Pomiar czasu
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    # Metryki
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X, y, cv=10)
    
    print(f"{name:<20} {train_acc:<12.4f} {test_acc:<12.4f} {cv_scores.mean():<12.4f} {cv_scores.std():<10.4f} {train_time:<8.4f}")
```

**Typowe obserwacje dla Iris:**

- Wszystkie modele osiągają ~95-97% dokładności (Iris jest prosty)
- XGBoost może mieć lekko lepszą stabilność (niższe std w CV)
- Różnice są małe - prawdziwa siła XGBoost ujawnia się na trudniejszych zbiorach

## 5. XGBoost NA TRUDNIEJSZYM ZBIORZE - DIGITS

**Pełna analiza**

```python
import xgboost as xgb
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
X, y = digits.data, digits.target

print("ZBIÓR DIGITS")
print("-" * 40)
print(f"Liczba próbek: {X.shape[0]}")
print(f"Liczba cech:   {X.shape[1]}")
print(f"Liczba klas:   {len(np.unique(y))}")

# 2. PODZIAŁ DANYCH
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. MODELE DO PORÓWNANIA
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest (100)': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost (100)': xgb.XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=6,
        random_state=42, 
        n_jobs=-1, 
        verbosity=0
    ),
    'XGBoost (200, lr=0.05)': xgb.XGBClassifier(
        n_estimators=200, 
        learning_rate=0.05, 
        max_depth=6,
        random_state=42, 
        n_jobs=-1, 
        verbosity=0
    )
}

# 4. PORÓWNANIE
print("\n" + "=" * 80)
print("PORÓWNANIE MODELI - DIGITS")
print("=" * 80)
print(f"{'Model':<25} {'Train Acc':<12} {'Test Acc':<12} {'CV Mean':<12} {'Czas [s]':<10}")
print("-" * 80)

results = {}
for name, model in models.items():
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    cv_scores = cross_val_score(model, X, y, cv=5)
    
    results[name] = cv_scores
    print(f"{name:<25} {train_acc:<12.4f} {test_acc:<12.4f} {cv_scores.mean():<12.4f} {train_time:<10.4f}")

# 5. WIZUALIZACJA BOXPLOT
plt.figure(figsize=(12, 6))
plt.boxplot(results.values(), tick_labels=results.keys())
plt.ylabel('Dokładność')
plt.title('Porównanie modeli - zbiór digits (5-fold CV)')
plt.xticks(rotation=15, ha='right')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()

# 6. SZCZEGÓŁOWA ANALIZA NAJLEPSZEGO XGBoost
best_xgb = models['XGBoost (200, lr=0.05)']
y_pred = best_xgb.predict(X_test)

print("\n" + "=" * 50)
print("RAPORT KLASYFIKACJI - XGBoost (200, lr=0.05)")
print("=" * 50)
print(classification_report(y_test, y_pred))

# 7. MACIERZ POMYŁEK
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Macierz pomyłek - XGBoost (digits)')
plt.colorbar()
plt.xlabel('Przewidziana klasa')
plt.ylabel('Prawdziwa klasa')

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.xticks(range(10))
plt.yticks(range(10))
plt.tight_layout()
plt.show()
```

**Typowe wyniki dla digits:**

- Decision Tree: ~83-85%
- Random Forest: ~96-97%
- XGBoost: ~96-98%

XGBoost i Random Forest osiągają podobne wyniki, ale XGBoost często ma lekką przewagę przy dobrym strojeniu.

## 6. WAŻNOŚĆ CECH W XGBoost

**Typy ważności cech**

XGBoost oferuje kilka sposobów oceny ważności cech:

1. **weight** - ile razy cecha była użyta do podziału
2. **gain** - średnia poprawa (redukcja straty) przy użyciu cechy
3. **cover** - średnia liczba próbek dotkniętych przez podziały na tej cechy

**Implementacja**

```python
import xgboost as xgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# Wczytanie i przygotowanie danych
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Trenowanie modelu
xgb_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                               random_state=42, n_jobs=-1, verbosity=0)
xgb_model.fit(X_train, y_train)

# Ważność cech (gain)
importance = xgb_model.feature_importances_

# Top 10 najważniejszych cech
top_indices = np.argsort(importance)[-10:][::-1]
top_importance = importance[top_indices]

plt.figure(figsize=(10, 6))
plt.barh(range(10), top_importance[::-1], color='steelblue')
plt.yticks(range(10), [f'Piksel {i}' for i in top_indices[::-1]])
plt.xlabel('Ważność (gain)')
plt.title('XGBoost - Top 10 najważniejszych pikseli (digits)')
plt.tight_layout()
plt.show()

# Wizualizacja ważności jako mapa pikseli
importance_matrix = importance.reshape(8, 8)

plt.figure(figsize=(8, 6))
plt.imshow(importance_matrix, cmap='hot')
plt.colorbar(label='Ważność')
plt.title('XGBoost - Ważność pikseli dla rozpoznawania cyfr')
plt.xlabel('Pozycja X')
plt.ylabel('Pozycja Y')

for i in range(9):
    plt.axhline(i - 0.5, color='gray', linewidth=0.5)
    plt.axvline(i - 0.5, color='gray', linewidth=0.5)

plt.tight_layout()
plt.show()

# Porównanie z Random Forest
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].imshow(rf_model.feature_importances_.reshape(8, 8), cmap='hot')
axes[0].set_title('Random Forest - Ważność pikseli')
axes[0].set_xlabel('Pozycja X')
axes[0].set_ylabel('Pozycja Y')

axes[1].imshow(xgb_model.feature_importances_.reshape(8, 8), cmap='hot')
axes[1].set_title('XGBoost - Ważność pikseli')
axes[1].set_xlabel('Pozycja X')
axes[1].set_ylabel('Pozycja Y')

plt.tight_layout()
plt.show()
```

## 7. EARLY STOPPING - ZAPOBIEGANIE OVERFITTINGOWI

**Czym jest Early Stopping?**

Early stopping to technika, która **automatycznie zatrzymuje trening**, gdy model przestaje się poprawiać na zbiorze walidacyjnym. Zapobiega to overfittingowi i oszczędza czas.

**Implementacja**

```python
import xgboost as xgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target

# Podział: train, validation, test
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.2, random_state=42)

print(f"Zbiór treningowy:   {X_train.shape[0]} próbek")
print(f"Zbiór walidacyjny:  {X_val.shape[0]} próbek")
print(f"Zbiór testowy:      {X_test.shape[0]} próbek")

# Model z early stopping
xgb_model = xgb.XGBClassifier(
    n_estimators=500,        # ustawiamy dużo - early stopping zatrzyma wcześniej
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
    early_stopping_rounds=20  # zatrzymaj jeśli 20 rund bez poprawy
)

# Trenowanie z monitorowaniem zbioru walidacyjnego
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=False
)

# Wyniki
print(f"\nLiczba użytych drzew: {xgb_model.best_iteration + 1} (z max {500})")
print(f"Najlepszy wynik walidacyjny: {xgb_model.best_score:.4f}")
print(f"\nDokładność na zbiorze testowym: {xgb_model.score(X_test, y_test):.4f}")

# Wizualizacja krzywej uczenia
results = xgb_model.evals_result()

plt.figure(figsize=(10, 6))
plt.plot(results['validation_0']['mlogloss'], label='Treningowy')
plt.plot(results['validation_1']['mlogloss'], label='Walidacyjny')
plt.axvline(x=xgb_model.best_iteration, color='red', linestyle='--', label=f'Early stop ({xgb_model.best_iteration})')
plt.xlabel('Liczba drzew (iteracji)')
plt.ylabel('Log Loss')
plt.title('XGBoost - Krzywa uczenia z Early Stopping')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
```

**Interpretacja krzywej uczenia**

- **Linia treningowa (niebieska)** - błąd na zbiorze treningowym, ciągle spada
- **Linia walidacyjna (pomarańczowa)** - błąd na zbiorze walidacyjnym
- **Punkt early stopping (czerwona linia)** - moment zatrzymania

Gdy linia walidacyjna zaczyna rosnąć, a treningowa dalej spada → **overfitting**!

## 8. STROJENIE HIPERPARAMETRÓW

**GridSearchCV dla XGBoost**

```python
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Siatka parametrów
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

# Bazowy model
xgb_base = xgb.XGBClassifier(random_state=42, n_jobs=-1, verbosity=0)

# Grid Search
grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

print("Rozpoczynam przeszukiwanie siatki parametrów...")
print(f"Liczba kombinacji: {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['learning_rate']) * len(param_grid['subsample']) * len(param_grid['colsample_bytree'])}")

grid_search.fit(X_train, y_train)

# Wyniki
print("\n" + "=" * 60)
print("WYNIKI GRID SEARCH")
print("=" * 60)
print(f"\nNajlepsze parametry:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")
print(f"\nNajlepsza dokładność CV: {grid_search.best_score_:.4f}")
print(f"Dokładność na zbiorze testowym: {grid_search.best_estimator_.score(X_test, y_test):.4f}")
```

**RandomizedSearchCV - szybsza alternatywa**

Dla dużych siatek parametrów lepiej użyć losowego przeszukiwania:

```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint
import xgboost as xgb

# Rozkłady parametrów (zamiast sztywnej siatki)
param_distributions = {
    'n_estimators': randint(50, 300),
    'max_depth': randint(3, 10),
    'learning_rate': uniform(0.01, 0.29),  # 0.01 do 0.30
    'subsample': uniform(0.6, 0.4),         # 0.6 do 1.0
    'colsample_bytree': uniform(0.6, 0.4),  # 0.6 do 1.0
    'min_child_weight': randint(1, 10),
    'gamma': uniform(0, 0.5)
}

xgb_base = xgb.XGBClassifier(random_state=42, n_jobs=-1, verbosity=0)

random_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=param_distributions,
    n_iter=50,  # liczba losowych kombinacji do sprawdzenia
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    random_state=42
)

print("Rozpoczynam losowe przeszukiwanie...")
random_search.fit(X_train, y_train)

print("\n" + "=" * 60)
print("WYNIKI RANDOMIZED SEARCH")
print("=" * 60)
print(f"\nNajlepsze parametry:")
for param, value in random_search.best_params_.items():
    print(f"   {param}: {value:.4f}" if isinstance(value, float) else f"   {param}: {value}")
print(f"\nNajlepsza dokładność CV: {random_search.best_score_:.4f}")
print(f"Dokładność na zbiorze testowym: {random_search.best_estimator_.score(X_test, y_test):.4f}")
```

## 9. WPŁYW LEARNING RATE I LICZBY DRZEW

**Eksperyment**

```python
import xgboost as xgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
import matplotlib.pyplot as plt
import numpy as np

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target

# Kombinacje do przetestowania
configs = [
    {'n_estimators': 50, 'learning_rate': 0.3, 'label': 'n=50, lr=0.3 (szybki)'},
    {'n_estimators': 100, 'learning_rate': 0.1, 'label': 'n=100, lr=0.1 (domyślny)'},
    {'n_estimators': 200, 'learning_rate': 0.05, 'label': 'n=200, lr=0.05'},
    {'n_estimators': 500, 'learning_rate': 0.01, 'label': 'n=500, lr=0.01 (powolny)'},
]

results = {}
print("WPŁYW LEARNING RATE I LICZBY DRZEW")
print("=" * 70)
print(f"{'Konfiguracja':<35} {'CV Mean':<12} {'CV Std':<12}")
print("-" * 70)

for config in configs:
    model = xgb.XGBClassifier(
        n_estimators=config['n_estimators'],
        learning_rate=config['learning_rate'],
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    
    cv_scores = cross_val_score(model, X, y, cv=5)
    results[config['label']] = cv_scores
    
    print(f"{config['label']:<35} {cv_scores.mean():<12.4f} {cv_scores.std():<12.4f}")

# Wizualizacja
plt.figure(figsize=(12, 6))
plt.boxplot(results.values(), tick_labels=results.keys())
plt.ylabel('Dokładność')
plt.title('Wpływ learning_rate i n_estimators na dokładność')
plt.xticks(rotation=15, ha='right')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()
```

**Wnioski:**

- Niższy learning rate z większą liczbą drzew często daje lepsze wyniki
- Ale różnica może być niewielka, a czas treningu znacznie dłuższy
- Optymalne ustawienia zależą od zbioru danych

## 10. XGBoost vs RANDOM FOREST - KIEDY CO WYBRAĆ?

**Porównanie cech**

| **Aspekt**            | **Random Forest**       | **XGBoost**                           |
|-----------------------|-------------------------|---------------------------------------|
| **Łatwość użycia**    | Prosty, mało parametrów | Więcej parametrów do strojenia        |
| **Overfitting**       | Naturalnie odporny      | Wymaga regularyzacji/early stopping   |
| **Wydajność**         | Dobra                   | Często lepsza (przy dobrym strojeniu) |
| **Czas treningu**     | Szybszy (równoległy)    | Wolniejszy (sekwencyjny)              |
| **Brakujące dane**    | Wymaga imputacji        | Obsługuje natywnie                    |
| **Interpretowalność** | Feature importance      | Feature importance + więcej opcji     |

**Praktyczne wskazówki**

**Wybierz Random Forest gdy:**

- Potrzebujesz szybkiego, działającego modelu "z pudełka"
- Nie masz czasu na strojenie parametrów
- Zbiór danych jest średniej wielkości
- Priorytetem jest stabilność, nie maksymalna dokładność

**Wybierz XGBoost gdy:**

- Zależy Ci na najlepszej możliwej dokładności
- Masz czas na strojenie hiperparametrów
- Pracujesz z dużymi zbiorami danych
- Masz brakujące wartości w danych
- Uczestniczysz w konkursie ML (Kaggle)

## PODSUMOWANIE

**Kluczowe cechy Gradient Boosting / XGBoost**

1. **Sekwencyjne uczenie** - każde drzewo poprawia błędy poprzednich
2. **Addytywny model** - końcowa predykcja to suma wszystkich drzew
3. **Learning rate** - kontroluje wkład każdego drzewa
4. **Regularyzacja** - wbudowana ochrona przed overfittingiem
5. **Early stopping** - automatyczne zatrzymanie treningu

**Najważniejsze parametry do pamiętania**

| **Parametr**          | **Co robi**        | **Jak wpływa na overfitting**     |
|-----------------------|--------------------|-----------------------------------|
| n_estimators          | Liczba drzew       | Więcej może powodować overfitting |
| learning_rate         | Tempo uczenia      | Niższe = mniej overfitting        |
| max_depth             | Głębokość drzew    | Niższe = mniej overfitting        |
| subsample             | % próbek na drzewo | Niższe = mniej overfitting        |
| colsample_bytree      | % cech na drzewo   | Niższe = mniej overfitting        |
| early_stopping_rounds | Kiedy zatrzymać    | Zapobiega overfitting             |

## ZADANIA PRAKTYCZNE

**Zadanie 1: Eksperyment z learning_rate**

Dla zbioru digits przetestuj learning_rate: 0.001, 0.01, 0.05, 0.1, 0.2, 0.3:

- Jak zmienia się dokładność?
- Jak zmienia się czas treningu?
- Jaki jest optymalny learning_rate przy n_estimators=100?

**Zadanie 2: Early Stopping w praktyce**

Zaimplementuj model XGBoost z early_stopping dla zbioru digits:

- Ustaw n_estimators=1000 i early_stopping_rounds=10, 20, 50
- Ile drzew faktycznie jest używanych?
- Narysuj krzywą uczenia dla każdego przypadku

**Zadanie 3: Wpływ głębokości drzew**

Porównaj XGBoost z max_depth: 2, 3, 6, 10, None:

- Która głębokość daje najlepsze wyniki?
- Jak głębokość wpływa na overfitting (różnica train vs test)?
- Porównaj z Random Forest o tej samej głębokości

**Zadanie 4: Regularyzacja**

Zbadaj wpływ parametrów regularyzacji:

- Przetestuj różne wartości reg_alpha (0, 0.1, 1, 10)
- Przetestuj różne wartości reg_lambda (0, 1, 5, 10)
- Która kombinacja daje najlepsze wyniki?

**Zadanie 5: Porównanie na różnych zbiorach**

Porównaj Random Forest i XGBoost na zbiorach:

- load_wine() (13 cech, 3 klasy)
- load_breast_cancer() (30 cech, 2 klasy)
- Który algorytm lepszy dla którego zbioru? Dlaczego?

**Zadanie 6: Optymalizacja z RandomizedSearchCV**

Użyj RandomizedSearchCV do znalezienia optymalnych parametrów XGBoost:

- Przetestuj co najmniej 100 kombinacji
- Porównaj z domyślnymi parametrami
- Ile wynosi poprawa dokładności?

**Zadanie 7 (zaawansowane): Analiza krzywej uczenia**

Dla najlepszego modelu XGBoost:

- Narysuj krzywą uczenia (accuracy vs liczba próbek treningowych)
- Czy model korzysta z większej ilości danych?
- Porównaj z krzywą uczenia Random Forest

## SŁOWNICZEK POJĘĆ

| **Termin**              | **Definicja**                                                                                |
|-------------------------|----------------------------------------------------------------------------------------------|
| **Boosting**            | Technika ensemble, gdzie modele trenowane są sekwencyjnie, każdy poprawia błędy poprzedniego |
| **Gradient Boosting**   | Boosting wykorzystujący gradient funkcji straty do kierowania uczeniem                       |
| **XGBoost**             | eXtreme Gradient Boosting - zoptymalizowana implementacja gradient boostingu                 |
| **Learning Rate (eta)** | Współczynnik określający wkład każdego drzewa do modelu końcowego                            |
| **Early Stopping**      | Technika zatrzymująca trening gdy model przestaje się poprawiać                              |
| **Residua**             | Różnica między predykcją a wartością prawdziwą - błędy modelu                                |
| **Regularyzacja**       | Techniki zapobiegające overfittingowi (L1, L2)                                               |
| **Subsample**           | Procent próbek używanych do treningu każdego drzewa                                          |
| **Colsample_bytree**    | Procent cech używanych do treningu każdego drzewa                                            |
