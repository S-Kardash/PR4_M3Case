
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split

if __name__ == '__main__':
    input_file = 'data_random_forests.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5
    )

    parameter_grid = [
        {'n_estimators': [50, 100, 150], 'max_depth': [2, 4, 6, 8]}
    ]

    for score in ['precision_weighted', 'recall_weighted']:
        print('=' * 60)
        print(f'Grid search for {score}')
        classifier = GridSearchCV(
            ExtraTreesClassifier(random_state=0),
            parameter_grid,
            cv=5,
            scoring=score
        )
        classifier.fit(X_train, y_train)

        print('\nBest parameters set found on development set:')
        print(classifier.best_params_)

        print('\nGrid scores on development set:')
        means = classifier.cv_results_['mean_test_score']
        stds = classifier.cv_results_['std_test_score']
        params = classifier.cv_results_['params']
        for mean, std, param in zip(means, stds, params):
            print(f'{mean:.3f} (+/- {2 * std:.3f}) for {param}')

        print('\nDetailed classification report:')
        y_pred = classifier.predict(X_test)
        print(classification_report(y_test, y_pred))
