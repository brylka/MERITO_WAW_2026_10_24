from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score

# załadowanie danych
iris = load_iris()
X, y = iris.data, iris.target

# podział na dane treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

# las losowych drzew decyzyjnych
rf_classifier = RandomForestClassifier(
                                    n_estimators=500,
                                    max_depth=None,
                                    min_samples_split=3,
                                    bootstrap=True,
                                    oob_score=True,
                                    n_jobs=-1,
                                    random_state=42)
rf_classifier.fit(X_train, y_train)


rf_train = rf_classifier.score(X_train, y_train)
rf_test = rf_classifier.score(X_test, y_test)
rf_cv = cross_val_score(rf_classifier, X, y, cv=10)

print("Las losowy: ")
print(f"Dokładność treningowa: {rf_train:.4f}")
print(f"Dokładność testowa: {rf_test:.4f}")
print(f"CV średnia: {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")

