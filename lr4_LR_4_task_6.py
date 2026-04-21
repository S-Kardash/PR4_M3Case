
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

if __name__ == '__main__':
    X, y = make_classification(
        n_samples=150,
        n_features=25,
        n_informative=6,
        n_redundant=0,
        random_state=7
    )

    selector = SelectKBest(f_classif, k=9)
    classifier = ExtraTreesClassifier(n_estimators=60, max_depth=4, random_state=7)

    pipeline = Pipeline([
        ('selector', selector),
        ('erf', classifier)
    ])

    pipeline.set_params(selector__k=7, erf__n_estimators=30)
    pipeline.fit(X, y)

    y_pred = pipeline.predict(X)
    print('Predicted output:')
    print(y_pred)
    print('\nScore:', pipeline.score(X, y))

    selected_features = pipeline.named_steps['selector'].get_support(indices=True)
    print('\nSelected feature indices:')
    print(selected_features)
