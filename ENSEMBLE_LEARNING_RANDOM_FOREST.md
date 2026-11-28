# Ensemble Learning – Random Forest

**Bartosz Bryniarski** · 2025

---

## Wprowadzenie do Ensemble Learning

Ensemble learning (uczenie zespołowe) to technika, w której łączymy wiele modeli, aby uzyskać lepsze wyniki niż pojedynczy model. Intuicja jest prosta: "mądrość tłumu" - wiele słabych modeli razem może być silniejsze niż jeden silny model.

Główne podejścia ensemble:

- **Bagging** (Bootstrap Aggregating) - trenujemy wiele modeli równolegle na różnych podzbiorach danych, wyniki uśredniamy. Przykład: Random Forest
- **Boosting** - trenujemy modele sekwencyjnie, każdy następny poprawia błędy poprzedniego. Przykłady: XGBoost, LightGBM

W tym materiale skupimy się na **Random Forest** - jednej z najpopularniejszych i najbardziej skutecznych metod ensemble.

## 1. PROBLEM Z POJEDYNCZYM DRZEWEM DECYZYJNYM

Zanim przejdziemy do lasów losowych, przypomnijmy sobie problem z pojedynczym drzewem decyzyjnym.

**Dlaczego jedno drzewo to za mało?**

Pojedyncze drzewo decyzyjne ma poważne wady:

- **Wysoka wariancja** - małe zmiany w danych mogą całkowicie zmienić strukturę drzewa
- **Przeuczenie (overfitting)** - głębokie drzewo idealnie dopasowuje się do danych treningowych, ale słabo generalizuje
- **Niestabilność** - drzewo jest bardzo wrażliwe na szum w danych

**Demonstracja problemu - pojedyncze drzewo na zbiorze Iris**

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
import numpy as np

# Wczytanie danych
iris = load_iris()
X, y = iris.data, iris.target

# Podział na zbiór treningowy i testowy
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Pojedyncze drzewo bez ograniczeń (pełna głębokość)
single_tree = DecisionTreeClassifier(random_state=42)
single_tree.fit(X_train, y_train)

# Ewaluacja
train_acc = single_tree.score(X_train, y_train)
test_acc = single_tree.score(X_test, y_test)

print("POJEDYNCZE DRZEWO DECYZYJNE")
print("-" * 40)
print(f"Dokładność na zbiorze treningowym: {train_acc:.4f}")
print(f"Dokładność na zbiorze testowym:    {test_acc:.4f}")
print(f"Różnica (overfitting):             {train_acc - test_acc:.4f}")

# Sprawdzenie stabilności - cross-validation
cv_scores = cross_val_score(single_tree, X, y, cv=10)
print(f"\nCross-validation (10-fold):")
print(f"Średnia dokładność: {cv_scores.mean():.4f}")
print(f"Odchylenie std:     {cv_scores.std():.4f}")
```

**Typowe wyniki:**

- Dokładność treningowa: 100% (idealne dopasowanie!)
- Dokładność testowa: ~95-98%
- Wysoka wariancja między foldami CV

To pokazuje klasyczny problem overfittingu - model "zapamiętuje" dane treningowe zamiast uczyć się ogólnych wzorców.

## 2. RANDOM FOREST - IDEA I DZIAŁANIE

**Czym jest Random Forest?**

Random Forest (Las Losowy) to zbiór wielu drzew decyzyjnych, które "głosują" nad końcową predykcją. Każde drzewo jest trenowane na nieco innych danych i z nieco innymi cechami, co sprawia, że las jako całość jest bardziej stabilny i odporny na overfitting.

**Jak działa Random Forest?**

Algorytm łączy dwie kluczowe techniki:

**1. Bagging (Bootstrap Aggregating):**

- Dla każdego drzewa losujemy **ze zwracaniem** podzbiór danych treningowych
- Każde drzewo "widzi" około 63% unikalnych próbek (reszta to duplikaty)
- Próbki nieużyte (Out-of-Bag, OOB) mogą służyć do walidacji

**2. Losowy wybór cech:**

- Przy każdym podziale węzła rozważamy tylko **losowy podzbiór cech**
- Domyślnie: √n cech dla klasyfikacji (gdzie n to liczba wszystkich cech)
- To "dekoreluje" drzewa - każde patrzy na dane z innej perspektywy

**Wizualizacja procesu**

```text
DANE TRENINGOWE
      │
      ▼
┌─────────────────────────────────────────────────┐
│           BOOTSTRAP SAMPLING                    │
│        (losowanie ze zwracaniem)                │
└─────────────────────────────────────────────────┘
      │              │              │
      ▼              ▼              ▼
┌──────────┐   ┌──────────┐   ┌──────────┐
│ Próbka 1 │   │ Próbka 2 │   │ Próbka 3 │   ... n_estimators
└──────────┘   └──────────┘   └──────────┘
      │              │              │
      ▼              ▼              ▼
┌──────────┐   ┌──────────┐   ┌──────────┐
│ Drzewo 1 │   │ Drzewo 2 │   │ Drzewo 3 │   (losowe cechy)
│ max_feat │   │ max_feat │   │ max_feat │
└──────────┘   └──────────┘   └──────────┘
      │              │              │
      └──────────────┼──────────────┘
                     ▼
            ┌────────────────┐
            │  GŁOSOWANIE    │
            │ WIĘKSZOŚCIOWE  │
            └────────────────┘
                     │
                     ▼
              FINALNA KLASA
```

**Dlaczego to działa?**

Wyobraź sobie, że pytasz 100 ekspertów o diagnozę:

- Każdy ekspert widzi nieco inne dane (bootstrap)
- Każdy ekspert specjalizuje się w innych aspektach (losowe cechy)
- Finalną decyzję podejmujecie przez głosowanie

Nawet jeśli pojedynczy ekspert się myli, większość prawdopodobnie ma rację!

## 3. IMPLEMENTACJA RANDOM FOREST - ZBIÓR IRIS

**Porównanie: Pojedyncze drzewo vs Las losowy**

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt

# 1. WCZYTANIE DANYCH
iris = load_iris()
X, y = iris.data, iris.target

# 2. PODZIAŁ NA ZBIÓR TRENINGOWY I TESTOWY
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 3. POJEDYNCZE DRZEWO DECYZYJNE
single_tree = DecisionTreeClassifier(random_state=42)
single_tree.fit(X_train, y_train)

# 4. LAS LOSOWY
random_forest = RandomForestClassifier(
    n_estimators=100,      # liczba drzew w lesie
    max_depth=None,        # brak ograniczenia głębokości
    min_samples_split=2,   # min. próbek do podziału węzła
    max_features='sqrt',   # √n cech przy każdym podziale
    bootstrap=True,        # losowanie ze zwracaniem
    oob_score=True,        # oblicz błąd Out-of-Bag
    random_state=42,
    n_jobs=-1              # użyj wszystkich rdzeni CPU
)
random_forest.fit(X_train, y_train)

# 5. PORÓWNANIE WYNIKÓW
print("=" * 60)
print("PORÓWNANIE: POJEDYNCZE DRZEWO vs RANDOM FOREST")
print("=" * 60)

# Pojedyncze drzewo
tree_train = single_tree.score(X_train, y_train)
tree_test = single_tree.score(X_test, y_test)
tree_cv = cross_val_score(single_tree, X, y, cv=10)

print("\nPOJEDYNCZE DRZEWO:")
print(f"   Dokładność treningowa: {tree_train:.4f}")
print(f"   Dokładność testowa:    {tree_test:.4f}")
print(f"   CV średnia:            {tree_cv.mean():.4f} (+/- {tree_cv.std():.4f})")

# Random Forest
rf_train = random_forest.score(X_train, y_train)
rf_test = random_forest.score(X_test, y_test)
rf_cv = cross_val_score(random_forest, X, y, cv=10)

print("\nRANDOM FOREST (100 drzew):")
print(f"   Dokładność treningowa: {rf_train:.4f}")
print(f"   Dokładność testowa:    {rf_test:.4f}")
print(f"   CV średnia:            {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")
print(f"   OOB score:             {random_forest.oob_score_:.4f}")

# 6. ANALIZA RÓŻNIC
print("\n" + "=" * 60)
print("ANALIZA")
print("=" * 60)
print(f"Różnica overfitting (train-test):")
print(f"   Drzewo: {tree_train - tree_test:.4f}")
print(f"   Las:    {rf_train - rf_test:.4f}")
print(f"\nStabilność (odchylenie std w CV):")
print(f"   Drzewo: {tree_cv.std():.4f}")
print(f"   Las:    {rf_cv.std():.4f}")
```

**Kluczowe parametry RandomForestClassifier**

| **Parametr**      | **Opis**                   | **Wartość domyślna** | **Wskazówki**                                   |
|-------------------|----------------------------|----------------------|-------------------------------------------------|
| n_estimators      | Liczba drzew w lesie       | 100                  | Więcej = lepiej, ale wolniej. Zazwyczaj 100-500 |
| max_depth         | Maksymalna głębokość drzew | None (bez limitu)    | Ogranicz przy overfittingu                      |
| min_samples_split | Min. próbek do podziału    | 2                    | Zwiększ przy overfittingu                       |
| min_samples_leaf  | Min. próbek w liściu       | 1                    | Zwiększ przy overfittingu                       |
| max_features      | Liczba cech przy podziale  | 'sqrt'               | 'sqrt', 'log2', int, float                      |
| bootstrap         | Czy losować ze zwracaniem  | True                 | False = każde drzewo widzi wszystko             |
| oob_score         | Czy liczyć błąd OOB        | False                | Przydatne do walidacji                          |
| n_jobs            | Liczba rdzeni CPU          | None (1)             | -1 = wszystkie rdzenie                          |
| random_state      | Ziarno losowości           | None                 | Ustaw dla powtarzalności                        |

**Out-of-Bag (OOB) Score**

OOB score to "darmowa" walidacja:

- Każde drzewo nie widzi ~37% próbek (out-of-bag)
- Te próbki służą do testowania tego konkretnego drzewa
- OOB score to uśredniona dokładność na próbkach OOB
- Przybliża wynik cross-validation bez dodatkowych obliczeń!

## 4. WAŻNOŚĆ CECH (Feature Importance)

Jedną z największych zalet Random Forest jest możliwość oceny, które cechy są najważniejsze dla klasyfikacji.

**Jak obliczana jest ważność?**

Domyślnie scikit-learn używa **Mean Decrease in Impurity (MDI)**:

- Dla każdej cechy sumujemy, jak bardzo zmniejsza ona "nieczystość" (Gini/entropia) we wszystkich węzłach wszystkich drzew
- Cechy częściej używane do podziałów i dające większą redukcję nieczystości są ważniejsze

**Implementacja**

```python
import pandas as pd
import matplotlib.pyplot as plt

# Ważność cech
feature_importance = pd.DataFrame({
    'cecha': iris.feature_names,
    'ważność': random_forest.feature_importances_
}).sort_values('ważność', ascending=False)

print("\nWAŻNOŚĆ CECH:")
print(feature_importance.to_string(index=False))

# Wizualizacja
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['cecha'], feature_importance['ważność'], color='forestgreen')
plt.xlabel('Ważność')
plt.title('Random Forest - Ważność cech (Iris)')
plt.gca().invert_yaxis()  # Najważniejsza cecha na górze
plt.tight_layout()
plt.show()
```

**Typowe wyniki dla Iris:**

- petal length i petal width - najważniejsze (>80% łącznej ważności)
- sepal length i sepal width - mniej istotne

To potwierdza intuicję biologiczną - płatki (petal) lepiej różnicują gatunki irysów niż działki kielicha (sepal).

## 5. WPŁYW LICZBY DRZEW

**Ile drzew potrzeba?**

```python
# Badanie wpływu liczby drzew
n_trees_range = [1, 5, 10, 25, 50, 100, 200, 300, 500]
train_scores = []
test_scores = []
oob_scores = []

for n_trees in n_trees_range:
    rf = RandomForestClassifier(
        n_estimators=n_trees,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    
    train_scores.append(rf.score(X_train, y_train))
    test_scores.append(rf.score(X_test, y_test))
    oob_scores.append(rf.oob_score_)

# Wizualizacja
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(n_trees_range, train_scores, 'b-o', label='Treningowa')
plt.plot(n_trees_range, test_scores, 'r-s', label='Testowa')
plt.plot(n_trees_range, oob_scores, 'g-^', label='OOB')
plt.xlabel('Liczba drzew')
plt.ylabel('Dokładność')
plt.title('Dokładność vs liczba drzew')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(n_trees_range, np.array(train_scores) - np.array(test_scores), 'purple', marker='o')
plt.xlabel('Liczba drzew')
plt.ylabel('Różnica (train - test)')
plt.title('Overfitting vs liczba drzew')
plt.grid(True)
plt.axhline(y=0, color='gray', linestyle='--')

plt.tight_layout()
plt.show()

print("\nWyniki dla różnej liczby drzew:")
print("-" * 50)
for i, n in enumerate(n_trees_range):
    print(f"n={n:3d}: Train={train_scores[i]:.4f}, Test={test_scores[i]:.4f}, OOB={oob_scores[i]:.4f}")
```

**Wnioski:**

- Dokładność szybko rośnie dla małej liczby drzew (1->50)
- Powyżej ~100 drzew przyrost jest minimalny
- Random Forest **nie przeuczy się** przy zbyt dużej liczbie drzew (w przeciwieństwie do pojedynczego drzewa!)
- Więcej drzew = dłuższy czas treningu, ale stabilniejsze wyniki

## 6. RANDOM FOREST NA TRUDNIEJSZYM ZBIORZE - DIGITS

Zbiór Iris jest prosty (4 cechy, 3 klasy, 150 próbek). Sprawdźmy Random Forest na trudniejszym problemie - rozpoznawaniu ręcznie pisanych cyfr.

**Opis zbioru digits**

- **Zadanie**: Rozpoznawanie cyfr 0-9
- **Cechy**: 64 (obrazy 8x8 pikseli)
- **Klasy**: 10 (cyfry 0-9)
- **Próbki**: 1797

**Implementacja**

```python
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# 1. WCZYTANIE DANYCH
digits = load_digits()
X, y = digits.data, digits.target

print("ZBIÓR DIGITS")
print("-" * 40)
print(f"Liczba próbek: {X.shape[0]}")
print(f"Liczba cech:   {X.shape[1]}")
print(f"Liczba klas:   {len(np.unique(y))}")

# 2. WIZUALIZACJA PRZYKŁADOWYCH CYFR
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f'Cyfra: {digits.target[i]}')
    ax.axis('off')
plt.suptitle('Przykładowe cyfry ze zbioru digits', fontsize=14)
plt.tight_layout()
plt.show()

# 3. PODZIAŁ DANYCH
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. PORÓWNANIE MODELI
print("\n" + "=" * 60)
print("PORÓWNANIE NA ZBIORZE DIGITS")
print("=" * 60)

# Pojedyncze drzewo
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
tree_cv = cross_val_score(tree, X, y, cv=5)

print("\nPOJEDYNCZE DRZEWO:")
print(f"   Dokładność treningowa: {tree.score(X_train, y_train):.4f}")
print(f"   Dokładność testowa:    {tree.score(X_test, y_test):.4f}")
print(f"   CV średnia:            {tree_cv.mean():.4f} (+/- {tree_cv.std():.4f})")

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    max_features='sqrt',
    oob_score=True,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_cv = cross_val_score(rf, X, y, cv=5)

print("\nRANDOM FOREST (100 drzew):")
print(f"   Dokładność treningowa: {rf.score(X_train, y_train):.4f}")
print(f"   Dokładność testowa:    {rf.score(X_test, y_test):.4f}")
print(f"   CV średnia:            {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")
print(f"   OOB score:             {rf.oob_score_:.4f}")

# 5. SZCZEGÓŁOWY RAPORT KLASYFIKACJI
y_pred = rf.predict(X_test)
print("\nRAPORT KLASYFIKACJI (Random Forest):")
print(classification_report(y_test, y_pred))

# 6. MACIERZ POMYŁEK
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title('Macierz pomyłek - Random Forest (digits)')
plt.colorbar()
plt.xlabel('Przewidziana klasa')
plt.ylabel('Prawdziwa klasa')

# Dodanie wartości do komórek
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.xticks(range(10))
plt.yticks(range(10))
plt.tight_layout()
plt.show()
```

**Analiza wyników na zbiorze digits**

**Typowe wyniki:**

- Pojedyncze drzewo: ~83-85% dokładności testowej
- Random Forest: ~96-98% dokładności testowej

To pokazuje prawdziwą siłę Random Forest - na trudniejszym problemie różnica jest dramatyczna!

**Wizualizacja ważności cech (pikseli)**

```python
# Ważność każdego piksela
importance_matrix = rf.feature_importances_.reshape(8, 8)

plt.figure(figsize=(8, 6))
plt.imshow(importance_matrix, cmap='hot')
plt.colorbar(label='Ważność')
plt.title('Ważność pikseli dla rozpoznawania cyfr')
plt.xlabel('Pozycja X')
plt.ylabel('Pozycja Y')

# Dodanie siatki
for i in range(9):
    plt.axhline(i - 0.5, color='gray', linewidth=0.5)
    plt.axvline(i - 0.5, color='gray', linewidth=0.5)

plt.tight_layout()
plt.show()
```

**Interpretacja:**

- Środkowe piksele są najważniejsze (tam "dzieje się" cyfra)
- Piksele na brzegach mają małą ważność (zwykle puste)
- To ma intuicyjny sens - cyfry różnią się głównie w środkowej części!

## 7. STROJENIE HIPERPARAMETRÓW (GridSearchCV)

**Automatyczne szukanie najlepszych parametrów**

```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Siatka parametrów do przeszukania
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'max_features': ['sqrt', 'log2']
}

# Grid Search z cross-validation
rf = RandomForestClassifier(random_state=42, n_jobs=-1)

grid_search = GridSearchCV(
    estimator=rf,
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
print("WYNIKI GRID SEARCH")
print("=" * 60)
print(f"\nNajlepsze parametry:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")
print(f"\nNajlepsza dokładność CV: {grid_search.best_score_:.4f}")

# Ewaluacja najlepszego modelu
best_rf = grid_search.best_estimator_
print(f"Dokładność na zbiorze testowym: {best_rf.score(X_test, y_test):.4f}")
```

**Wskazówki do strojenia**

1. **n_estimators**: Zacznij od 100, zwiększaj jeśli wyniki się poprawiają
2. **max_depth**: None działa dobrze, ogranicz jeśli overfitting
3. **min_samples_split**: 2-10, zwiększ przy overfittingu
4. **max_features**: 'sqrt' to dobry default dla klasyfikacji

## 8. PORÓWNANIE WIZUALNE - BOXPLOT

```python
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

# Wczytanie danych
digits = load_digits()
X, y = digits.data, digits.target

# Modele do porównania
models = {
    'Drzewo (bez limitu)': DecisionTreeClassifier(random_state=42),
    'Drzewo (max_depth=10)': DecisionTreeClassifier(max_depth=10, random_state=42),
    'RF (10 drzew)': RandomForestClassifier(n_estimators=10, random_state=42),
    'RF (50 drzew)': RandomForestClassifier(n_estimators=50, random_state=42),
    'RF (100 drzew)': RandomForestClassifier(n_estimators=100, random_state=42),
    'RF (200 drzew)': RandomForestClassifier(n_estimators=200, random_state=42)
}

# Cross-validation dla każdego modelu
results = {}
print("Obliczam cross-validation dla każdego modelu...")
for name, model in models.items():
    cv_scores = cross_val_score(model, X, y, cv=10)
    results[name] = cv_scores
    print(f"{name:25s}: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Boxplot
plt.figure(figsize=(12, 6))
plt.boxplot(results.values(), tick_labels=results.keys())
plt.ylabel('Dokładność')
plt.title('Porównanie modeli - zbiór digits (10-fold CV)')
plt.xticks(rotation=30, ha='right')
plt.grid(True, axis='y')
plt.tight_layout()
plt.show()
```

## PODSUMOWANIE

**Kluczowe zalety Random Forest**

| **Aspekt**        | **Pojedyncze drzewo** | **Random Forest**                     |
|-------------------|-----------------------|---------------------------------------|
| Overfitting       | Wysokie ryzyko        | Niskie ryzyko                         |
| Stabilność        | Niska                 | Wysoka                                |
| Dokładność        | Średnia               | Wysoka                                |
| Interpretowalność | Wysoka                | Średnia (ale mamy feature importance) |
| Czas treningu     | Szybki                | Wolniejszy                            |
| Równoległość      | Nie                   | Tak (n_jobs=-1)                       |

**Kiedy używać Random Forest?**

**Idealny dla:**

- Problemów klasyfikacji i regresji
- Danych tabelarycznych (cechy numeryczne i kategoryczne)
- Gdy potrzebujesz dobrej dokładności "out of the box"
- Gdy chcesz poznać ważność cech
- Gdy masz dużo cech (wysoka wymiarowość)

**Mniej odpowiedni dla:**

- Bardzo dużych zbiorów danych (wolniejszy niż boosting)
- Gdy potrzebujesz pełnej interpretowalności każdej decyzji
- Danych sekwencyjnych (tekst, szeregi czasowe) - lepsze są inne metody

**Random Forest vs inne metody**

| **Metoda**        | **Zaleta względem RF**   | **Wada względem RF**                     |
|-------------------|--------------------------|------------------------------------------|
| Pojedyncze drzewo | Pełna interpretowalność  | Gorsza dokładność, overfitting           |
| KNN               | Prostota                 | Wolne predykcje, curse of dimensionality |
| Naive Bayes       | Bardzo szybki            | Założenie niezależności                  |
| Gradient Boosting | Często lepsza dokładność | Wolniejszy, trudniejszy w strojeniu      |

## ZADANIA PRAKTYCZNE

**Zadanie 1: Eksperyment z liczbą drzew**

Dla zbioru digits zbadaj wpływ liczby drzew (1, 5, 10, 25, 50, 100, 200, 500):

- Narysuj wykres dokładności testowej vs liczba drzew
- Narysuj wykres czasu treningu vs liczba drzew (użyj time.time())
- Od jakiej liczby drzew wyniki się stabilizują?
- Jaki jest optymalny kompromis między dokładnością a czasem?

**Zadanie 2: Wpływ max_features**

Porównaj Random Forest z różnymi wartościami max_features:

- 'sqrt' (domyślnie)
- 'log2'
- None (wszystkie cechy)
- 0.5 (50% cech)

Który wariant daje najlepsze wyniki dla digits? Dlaczego?

**Zadanie 3: Analiza błędów**

Dla najlepszego modelu Random Forest na zbiorze digits:

- Znajdź próbki, które model źle klasyfikuje
- Zwizualizuj te błędnie sklasyfikowane cyfry
- Czy widzisz wzorzec? Które cyfry są najczęściej mylone?

**Zadanie 4: Porównanie z poprzednimi modelami**

Dodaj do porównania modele z poprzednich zajęć (KNN, Naive Bayes):

- Który model jest najlepszy dla digits?
- Który jest najszybszy?
- Który ma najniższą wariancję w cross-validation?

**Zadanie 5: Własny eksperyment**

Wybierz inny zbiór danych (np. wine, breast_cancer) i:

- Przeprowadź pełną analizę z Random Forest
- Porównaj z pojedynczym drzewem
- Zinterpretuj ważność cech - czy wyniki mają sens?
- Użyj GridSearchCV do znalezienia optymalnych parametrów

**Zadanie 6 (zaawansowane): OOB vs Cross-Validation**

Dla zbioru digits porównaj:

- OOB score
- 5-fold cross-validation score
- 10-fold cross-validation score

Czy OOB jest dobrym przybliżeniem CV? Kiedy warto używać OOB zamiast CV?

## SŁOWNICZEK POJĘĆ

| **Termin**             | **Definicja**                                                                                                 |
|------------------------|---------------------------------------------------------------------------------------------------------------|
| **Bagging**            | Bootstrap Aggregating - technika ensemble polegająca na trenowaniu wielu modeli na różnych podzbiorach danych |
| **Bootstrap**          | Losowanie ze zwracaniem - technika tworzenia próbek, gdzie ten sam element może być wybrany wielokrotnie      |
| **Ensemble**           | Zespół modeli - połączenie wielu modeli w celu uzyskania lepszych predykcji                                   |
| **Feature Importance** | Ważność cech - miara wpływu każdej cechy na predykcje modelu                                                  |
| **n_estimators**       | Liczba drzew w lesie losowym                                                                                  |
| **max_features**       | Liczba cech rozważanych przy każdym podziale węzła                                                            |
| **OOB (Out-of-Bag)**   | Próbki nieużyte do treningu danego drzewa, służące do walidacji                                               |
| **Random Forest**      | Las losowy - ensemble wielu drzew decyzyjnych z baggingiem i losowym wyborem cech                             |
