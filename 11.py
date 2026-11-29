from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
import matplotlib.pyplot as plt
import numpy as np

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

n_trees_range = [10, 20, 30, 40, 50, 100]#, 200, 300, 400, 500, 1000]
min_samples_split_range = [2,3]
train_scores = []
test_scores = []
cv_means = []
cv_stds = []

for n_trees in n_trees_range:
    for n_min_samples_split in min_samples_split_range:
        rf_classifier = RandomForestClassifier(
                                            n_estimators=n_trees,
                                            max_depth=None,
                                            min_samples_split=n_min_samples_split,
                                            bootstrap=True,
                                            oob_score=True,
                                            n_jobs=-1,
                                            random_state=42)
        rf_classifier.fit(X_train, y_train)


        train_scores.append(rf_classifier.score(X_train, y_train))
        test_scores.append(rf_classifier.score(X_test, y_test))
        rf_cv = cross_val_score(rf_classifier, X, y, cv=10)
        cv_means.append(rf_cv.mean())
        cv_stds.append(rf_cv.std())

print("Wyniki dla różnej ilości drzew:")
for i, n in enumerate(n_trees_range):
    print(f"n={n:4d} Train={train_scores[i]:.4f} Test={test_scores[i]:.4f} CV={cv_means[i]:.4f} (+/- {cv_stds[i]:.4f})")

cv_means = np.array(cv_means)
cv_stds = np.array(cv_stds)

# plt.figure(figsize=(10,6))
# plt.plot(n_trees_range, train_scores, color='blue', marker='o', label="Treningowa")
# plt.plot(n_trees_range, test_scores, color='red', marker='s', label="Testowa")
# plt.plot(n_trees_range, cv_means, color='magenta', marker='d', label="CV")
# plt.fill_between(n_trees_range, cv_means - cv_stds, cv_means + cv_stds, color='magenta', alpha=0.2, label="CV +/- std")
# plt.xscale('log')
# plt.grid(True)
# plt.legend()
# plt.show()