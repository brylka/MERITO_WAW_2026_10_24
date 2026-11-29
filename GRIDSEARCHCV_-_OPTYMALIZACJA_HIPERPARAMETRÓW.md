# GridSearchCV – optymalizacja hiperparametrów

## Wprowadzenie

**GridSearchCV** to narzędzie z biblioteki scikit-learn, które automatycznie znajduje najlepsze parametry dla modelu machine learning. Zamiast ręcznie testować różne kombinacje parametrów, GridSearchCV robi to za Ciebie!

**Jak to działa?**

Wyobraź sobie, że masz model drzewa decyzyjnego i chcesz znaleźć najlepsze wartości dla:

- max_depth (głębokość drzewa)
- min_samples_split (minimalna liczba próbek do podziału)

**Bez GridSearchCV:**

```python
# Musisz ręcznie testować każdą kombinację:
for depth in [2, 3, 4, 5]:
    for split in [2, 5, 10]:
        model = DecisionTreeClassifier(max_depth=depth, min_samples_split=split)
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test)
        # zapisz wyniki...
```

**Z GridSearchCV:**

```python
# GridSearchCV robi to wszystko automatycznie!
param_grid = {
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(model, param_grid, cv=5)
grid_search.fit(X_train, y_train)
print(grid_search.best_params_)  # Najlepsze parametry!
```

## Kluczowe pojęcia

**1. Hiperparametry**

**Parametry, które ustawiamy PRZED treningiem modelu.**

Przykłady:

- Dla drzewa decyzyjnego: max_depth, min_samples_split
- Dla KNN: n_neighbors, metric
- Dla regresji: alpha, penalty

**2. Siatka parametrów (Parameter Grid)**

**Wszystkie kombinacje parametrów do przetestowania.**

```python
param_grid = {
    'max_depth': [2, 3, 4, 5, 6],           # 5 wartości
    'min_samples_split': [2, 5, 10, 15]     # 4 wartości
}
# Łącznie: 5 × 4 = 20 kombinacji
```

**3. Cross-Validation (CV)**

**Metoda oceny modelu na różnych fragmentach danych.**

Dla cv=5 (5-fold cross-validation):

1. Dane dzielone na 5 części
2. Model trenowany 5 razy
3. Za każdym razem inna część jest zbiorem testowym
4. Wynik końcowy = średnia z 5 prób

**Dlaczego to ważne?**

- Pojedynczy podział train/test może być przypadkowy
- CV daje bardziej wiarygodną ocenę modelu

**4. Scoring (Metryka oceny)**

**Jak mierzymy, który model jest lepszy?**

Przykłady:

- 'accuracy' - procent poprawnych predykcji
- 'f1' - średnia harmoniczna precision i recall
- 'roc_auc' - pole pod krzywą ROC

## Implementacja - Kompletny kod

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. WCZYTANIE DANYCH
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. DEFINICJA PARAMETRÓW
param_grid = {
    'max_depth': [2, 3, 4, 5, 6],
    'min_samples_split': [2, 5, 10, 15]
}

# 3. GRIDSEARCHCV
model = DecisionTreeClassifier(random_state=42)
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    return_train_score=True  # ważne dla wizualizacji!
)

print("Przeszukuję parametry...")
grid_search.fit(X_train, y_train)

# 4. PRZYGOTOWANIE DANYCH DO WIZUALIZACJI
results = pd.DataFrame(grid_search.cv_results_)

# ==============================================================================
# WIZUALIZACJA 1: HEATMAPA WYNIKÓW
# ==============================================================================
plt.figure(figsize=(10, 6))

# Pivot table dla heatmapy
pivot_table = results.pivot_table(
    values='mean_test_score',
    index='param_max_depth',
    columns='param_min_samples_split'
)

# Rysowanie heatmapy
im = plt.imshow(pivot_table, cmap='RdYlGn', aspect='auto')
plt.colorbar(im, label='Accuracy')

# Ustawienia osi
plt.xticks(range(len(pivot_table.columns)), pivot_table.columns)
plt.yticks(range(len(pivot_table.index)), pivot_table.index)
plt.xlabel('min_samples_split', fontsize=12)
plt.ylabel('max_depth', fontsize=12)
plt.title('GridSearchCV - Heatmapa wyników\n(zielone = lepsze, czerwone = gorsze)', fontsize=14)

# Dodanie wartości w komórkach
for i in range(len(pivot_table.index)):
    for j in range(len(pivot_table.columns)):
        text = plt.text(j, i, f'{pivot_table.iloc[i, j]:.3f}',
                       ha="center", va="center", color="black", fontsize=9)

plt.tight_layout()
plt.show()

# ==============================================================================
# WIZUALIZACJA 2: WYKRES SŁUPKOWY TOP 10 KOMBINACJI
# ==============================================================================
plt.figure(figsize=(12, 6))

# Sortowanie wyników
results_sorted = results.sort_values('mean_test_score', ascending=False).head(10)

# Tworzenie etykiet
labels = [f"depth={row['param_max_depth']}\nsplit={row['param_min_samples_split']}"
          for _, row in results_sorted.iterrows()]

# Wykres słupkowy
bars = plt.bar(range(len(results_sorted)), results_sorted['mean_test_score'],
               color='skyblue', edgecolor='navy')

# Podświetlenie najlepszego wyniku
bars[0].set_color('gold')
bars[0].set_edgecolor('orange')
bars[0].set_linewidth(3)

plt.xticks(range(len(results_sorted)), labels, rotation=45, ha='right')
plt.ylabel('Accuracy (CV)', fontsize=12)
plt.title('GridSearchCV - Top 10 kombinacji parametrów', fontsize=14)
plt.ylim([results_sorted['mean_test_score'].min() - 0.01,
          results_sorted['mean_test_score'].max() + 0.01])
plt.axhline(y=results_sorted['mean_test_score'].iloc[0],
            color='red', linestyle='--', alpha=0.5, label='Najlepszy wynik')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# ==============================================================================
# WIZUALIZACJA 3: WPŁYW POSZCZEGÓLNYCH PARAMETRÓW
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Wykres 1: Wpływ max_depth
depth_scores = results.groupby('param_max_depth')['mean_test_score'].mean()
axes[0].plot(depth_scores.index, depth_scores.values, 'o-', linewidth=2, markersize=8, color='blue')
axes[0].set_xlabel('max_depth', fontsize=12)
axes[0].set_ylabel('Średnia accuracy', fontsize=12)
axes[0].set_title('Wpływ max_depth na wyniki', fontsize=13)
axes[0].grid(True, alpha=0.3)
axes[0].fill_between(depth_scores.index, depth_scores.values, alpha=0.3)

# Wykres 2: Wpływ min_samples_split
split_scores = results.groupby('param_min_samples_split')['mean_test_score'].mean()
axes[1].plot(split_scores.index, split_scores.values, 'o-', linewidth=2, markersize=8, color='green')
axes[1].set_xlabel('min_samples_split', fontsize=12)
axes[1].set_ylabel('Średnia accuracy', fontsize=12)
axes[1].set_title('Wpływ min_samples_split na wyniki', fontsize=13)
axes[1].grid(True, alpha=0.3)
axes[1].fill_between(split_scores.index, split_scores.values, alpha=0.3, color='green')

plt.tight_layout()
plt.show()

# ==============================================================================
# PODSUMOWANIE
# ==============================================================================
print("\n" + "="*60)
print("NAJLEPSZE PARAMETRY:", grid_search.best_params_)
print(f"NAJLEPSZY WYNIK (CV): {grid_search.best_score_:.4f}")
print(f"WYNIK NA ZBIORZE TESTOWYM: {grid_search.score(X_test, y_test):.4f}")
print(f"PRZETESTOWANO {len(results)} kombinacji")
print("="*60)
```

## Interpretacja wyników

**Przykładowe wyniki:**

```text
NAJLEPSZE PARAMETRY: {'max_depth': 4, 'min_samples_split': 10}
NAJLEPSZY WYNIK (CV): 0.9429
WYNIK NA ZBIORZE TESTOWYM: 0.9556
PRZETESTOWANO 20 kombinacji
```

**Co to oznacza?**

1. **Najlepsze parametry:** max_depth=4, min_samples_split=10

    - GridSearchCV przetestował 20 kombinacji

    - Ta kombinacja dała najwyższą dokładność

2. **Wynik CV (0.9429):** Średnia z 5-fold cross-validation

    - Model poprawnie klasyfikuje ~94% próbek na zbiorze treningowym

3. **Wynik testowy (0.9556):** Dokładność na zbiorze testowym

    - Model dobrze generalizuje na nowych danych

    - Wyższy niż CV - dobry znak!

## Interpretacja wizualizacji

### Wizualizacja 1: Heatmapa wyników

**Co pokazuje:**

- Każda komórka = jedna kombinacja parametrów
- **Kolor:**

  - **Zielony** = wysoka dokładność (lepsze)

  - **Żółty** = średnia dokładność

  - **Czerwony** = niska dokładność (gorsze)

- **Liczby w komórkach** = dokładna wartość accuracy

**Jak czytać:**

- **Najlepsze wyniki (ciemnozielone):** max_depth=4,5,6 i min_samples_split=10
- **Najgorsze wyniki (czerwone):** max_depth=2 (za płytkie drzewo)
- **Wzorzec:** Drzewa zbyt płytkie (max_depth=2) mają niską dokładność

**Wnioski:**

- Zwiększenie głębokości drzewa z 2 do 3-4 znacznie poprawia wyniki
- min_samples_split=10 daje najlepsze rezultaty (zapobiega overfittingowi)
- Dla max_depth≥4 wyniki są stabilne (~0.93-0.94)

### Wizualizacja 2: Top 10 kombinacji parametrów

**Co pokazuje:**

- 10 najlepszych kombinacji parametrów posortowane malejąco
- **Złoty słupek** = absolutnie najlepsza kombinacja
- **Czerwona linia przerywana** = poziom najlepszego wyniku (do porównania)

**Jak czytać:**

- **1. miejsce (złoty):** depth=4, split=10 - accuracy ~0.943
- **2-3. miejsce (jasnoniebieski):** depth=5/4, split=10 - accuracy ~0.943
- **Reszta kombinacji:** Również dobre wyniki (~0.933)

**Wnioski:**

- Różnice między najlepszymi kombinacjami są małe (0.943 vs 0.933)
- Kilka kombinacji daje podobnie dobre wyniki
- split=10 dominuje w top 3 - jest to stabilna wartość

### Wizualizacja 3: Wpływ poszczególnych parametrów

**Lewy wykres - Wpływ max_depth:**

**Co pokazuje:**

- Jak zmienia się średnia dokładność wraz ze wzrostem głębokości drzewa
- Uśrednione dla wszystkich wartości min_samples_split

**Jak czytać:**

- **max_depth=2:** Dokładność ~0.89 (najniższa)
- **max_depth=3:** Skok do ~0.91
- **max_depth=4-6:** Stabilna dokładność ~0.93

**Wnioski:**

- Drzewa zbyt płytkie (depth=2) są za słabe (underfitting)
- Optymalna głębokość: 3-4
- Dalsze zwiększanie głębokości nie poprawia wyników znacząco

**Prawy wykres - Wpływ min_samples_split:**

**Co pokazuje:**

- Jak zmienia się dokładność wraz ze wzrostem minimalnej liczby próbek do podziału
- Uśrednione dla wszystkich wartości max_depth

**Jak czytać:**

- **split=2:** ~0.925 (nieco niższy)
- **split=5:** ~0.926
- **split=10:** ~0.929 (najwyższy)
- **split=15:** ~0.927 (lekki spadek)

**Wnioski:**

- min_samples_split=10 daje najlepsze wyniki
- Zbyt mała wartość (2) może prowadzić do overfittingu
- Zbyt duża wartość (15) może ograniczać możliwości modelu

## Kluczowe parametry GridSearchCV

**estimator**

**Model do optymalizacji**

```python
model = DecisionTreeClassifier(random_state=42)
```

**param_grid**

**Słownik z parametrami do przetestowania**

```python
param_grid = {
    'max_depth': [2, 3, 4, 5, 6],
    'min_samples_split': [2, 5, 10, 15]
}
```

**cv**

**Liczba foldów w cross-validation**

- cv=5 (domyślnie) - 5-fold CV
- Im większa wartość, tym dłużej trwa, ale bardziej wiarygodne wyniki

**scoring**

**Metryka do optymalizacji**

- 'accuracy' - procent poprawnych predykcji
- 'f1' - dla niezbalansowanych klas
- 'roc_auc' - dla problemów binarnych

**return_train_score**

**Czy zwracać wyniki na zbiorze treningowym?**

- True - przydatne do wykrywania overfittingu
- False (domyślnie) - szybsze obliczenia

### Dostęp do wyników

Po wywołaniu grid_search.fit(), mamy dostęp do:

**Najlepsze parametry**

```python
print(grid_search.best_params_)
# {'max_depth': 4, 'min_samples_split': 10}
```

**Najlepszy wynik**

```python
print(grid_search.best_score_)
# 0.9429
```

**Najlepszy model**

```python
best_model = grid_search.best_estimator_
# Możesz od razu używać tego modelu do predykcji!
```

**Wszystkie wyniki**

```python
results = pd.DataFrame(grid_search.cv_results_)
# DataFrame ze wszystkimi kombinacjami i ich wynikami
```

**Predykcja**

```python
# GridSearchCV automatycznie używa najlepszego modelu
y_pred = grid_search.predict(X_test)
```

## Zalety i wady GridSearchCV

**Zalety:**

1. **Automatyzacja** - nie musisz ręcznie testować każdej kombinacji
2. **Cross-validation** - bardziej wiarygodne wyniki niż pojedynczy train/test split
3. **Prosty w użyciu** - kilka linijek kodu
4. **Zwraca najlepszy model** - gotowy do użycia
5. **Kompletne informacje** - masz dostęp do wszystkich wyników

**Wady:**

1. **Wolny** - testuje WSZYSTKIE kombinacje

    - Dla wielu parametrów może trwać godzinami

    - Przykład: 10 parametrów × 10 wartości = 10 miliardów kombinacji!

2. **Wymaga dużo pamięci** - przechowuje wszystkie wyniki
3. **Może przegapić optima** - jeśli najlepsza wartość jest poza siatką

## Kiedy używać GridSearchCV?

**Używaj gdy:**

- Masz **niewielką liczbę parametrów** do testowania (2-4 parametry)
- Masz **mały lub średni dataset** (do 100k próbek)
- Chcesz **dokładne wyniki** - przetestować każdą kombinację
- Masz **czas** na oczekiwanie (minuty/godziny)

**Nie używaj gdy:**

- Masz **dużo parametrów** (>5 parametrów) → użyj **RandomizedSearchCV**
- Masz **ogromny dataset** (miliony próbek) → za wolne
- Chcesz **szybkie wyniki** → użyj **RandomizedSearchCV**
- Testujesz **ciągłe wartości** (np. learning_rate od 0.0001 do 1.0) → użyj **RandomizedSearchCV**

## Praktyczne wskazówki

**1. Zacznij od szerokiego zakresu**

```python
# Pierwsza iteracja - szeroki zakres
param_grid = {
    'max_depth': [2, 5, 10, 20, None],
    'min_samples_split': [2, 10, 50, 100]
}
```

**2. Zawęź zakres wokół najlepszych wartości**

```python
# Druga iteracja - precyzyjny zakres
param_grid = {
    'max_depth': [3, 4, 5, 6, 7],
    'min_samples_split': [8, 9, 10, 11, 12]
}
```

**3. Monitoruj czas wykonania**

```python
import time
start = time.time()
grid_search.fit(X_train, y_train)
print(f"Czas: {time.time() - start:.2f} sekund")
```

**4. Zapisz wyniki**

```python
# Zapisz najlepszy model
import joblib
joblib.dump(grid_search.best_estimator_, 'best_model.pkl')

# Zapisz wszystkie wyniki
results.to_csv('grid_search_results.csv', index=False)
```

**5. Równoległe przetwarzanie**

```python
# Przyspiesz obliczenia używając wielu rdzeni
grid_search = GridSearchCV(
    model, param_grid, cv=5, 
    n_jobs=-1  # Użyj wszystkich dostępnych rdzeni
)
```

## Porównanie: GridSearchCV vs RandomizedSearchCV

| **Cecha**         | **GridSearchCV**                        | **RandomizedSearchCV**         |
|-------------------|-----------------------------------------|--------------------------------|
| **Metoda**        | Testuje WSZYSTKIE kombinacje            | Testuje LOSOWĄ próbkę          |
| **Szybkość**      | Wolniejszy                              | Szybszy                        |
| **Dokładność**    | Gwarantuje znalezienie optimum w siatce | Może przegapić optimum         |
| **Parametry**     | param_grid (lista wartości)             | param_distributions (rozkłady) |
| **Liczba testów** | Automatyczna (wszystkie)                | Określasz n_iter               |
| **Kiedy użyć**    | Niewiele parametrów                     | Dużo parametrów                |

**Przykład:**

- GridSearchCV z 5 parametrami × 10 wartości = **100,000 kombinacji**
- RandomizedSearchCV z n_iter=100 = tylko **100 testów**
