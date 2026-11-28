from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

for n_trees in [10,20,30,40, 50,100,200,300,400,500,1000]:
    rf_classifier = RandomForestClassifier(
                                        n_estimators=n_trees,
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

    print(f"Las losowy {n_trees}: ")
    print(f"Dokładność treningowa: {rf_train:.4f}")
    print(f"Dokładność testowa: {rf_test:.4f}")
    print(f"CV średnia: {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")

