from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn import tree

# załadowanie danych
iris = load_iris()
X, y = iris.data, iris.target
# print(iris)

# podział na dane treningowe i testowe
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
# , stratify=y
# pojedyncze drzewo decyzyjne
dt_classifier = DecisionTreeClassifier(max_depth=None,
                                       min_samples_split=3,
                                       random_state=42)
dt_classifier.fit(X_train, y_train)

# las losowych drzew decyzyjnych
rf_classifier = RandomForestClassifier(
                                    n_estimators=100,
                                    max_depth=None,
                                    min_samples_split=3,
                                    bootstrap=True,
                                    oob_score=True,
                                    n_jobs=-1,
                                    random_state=42)
rf_classifier.fit(X_train, y_train)

dt_train = dt_classifier.score(X_train, y_train)
dt_test = dt_classifier.score(X_test, y_test)
dt_cv = cross_val_score(dt_classifier, X, y, cv=10)

print("Pojedyncze drzewo: ")
print(f"Dokładność treningowa: {dt_train:.4f}")
print(f"Dokładność testowa: {dt_test:.4f}")
print(f"CV średnia: {dt_cv.mean():.4f} (+/- {dt_cv.std():.4f})")

rf_train = rf_classifier.score(X_train, y_train)
rf_test = rf_classifier.score(X_test, y_test)
rf_cv = cross_val_score(rf_classifier, X, y, cv=10)

print("Las losowy: ")
print(f"Dokładność treningowa: {rf_train:.4f}")
print(f"Dokładność testowa: {rf_test:.4f}")
print(f"CV średnia: {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")








# # predukcja - odpytanie modelu
# y_pred = rf_classifier.predict(X_test)







# wyświetlenie dokładności
# score = accuracy_score(y_test, y_pred)
# print(f"Dokładność modelu: {score:.4f} ({score * 100:.2f}%)")

# print(classification_report(y_test, y_pred, target_names=iris.target_names))
#
# plt.figure(figsize=(15, 15))
# tree.plot_tree(dt_classifier,
#                feature_names=iris.feature_names,
#                class_names=iris.target_names,
#                filled=True)
# plt.show()

# print(y_test)
# print(y_pred)




# print(iris.data)
# print(iris.target)
