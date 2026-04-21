
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.utils import shuffle

def load_dataset():
    feature_names = None

    try:
        df = pd.read_csv('BostonHousing.csv')
        X = df.drop(columns=['medv']).values
        y = df['medv'].values
        feature_names = df.drop(columns=['medv']).columns.to_numpy()
        dataset_name = 'BostonHousing.csv'
    except Exception:
        from sklearn.datasets import load_diabetes
        dataset = load_diabetes()
        X = dataset.data
        y = dataset.target
        feature_names = np.array(dataset.feature_names)
        dataset_name = 'load_diabetes (fallback)'

    return X, y, feature_names, dataset_name

if __name__ == '__main__':
    X, y, feature_names, dataset_name = load_dataset()
    X, y = shuffle(X, y, random_state=7)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=7
    )

    regressor = AdaBoostRegressor(
        DecisionTreeRegressor(max_depth=4),
        n_estimators=400,
        random_state=7
    )
    regressor.fit(X_train, y_train)

    y_pred = regressor.predict(X_test)
    print(f'Mean absolute error = {mean_absolute_error(y_test, y_pred):.3f}')
    print(f'Mean squared error = {mean_squared_error(y_test, y_pred):.3f}')

    feature_importance = regressor.feature_importances_
    feature_importance = 100.0 * (feature_importance / feature_importance.max())
    sorted_idx = np.argsort(feature_importance)

    pos = np.arange(sorted_idx.shape[0]) + 0.5
    plt.figure(figsize=(10, 6))
    plt.barh(pos, feature_importance[sorted_idx], align='center')
    plt.yticks(pos, feature_names[sorted_idx])
    plt.xlabel('Relative importance')
    plt.title('Feature importance using AdaBoost regressor')
    plt.tight_layout()
    plt.savefig('LR_4_task_4_feature_importance.png', dpi=200, bbox_inches='tight')
    plt.close()

    print('\nSorted feature importance:')
    for name, value in zip(feature_names[sorted_idx][::-1], feature_importance[sorted_idx][::-1]):
        print(f'{name}: {value:.2f}')
