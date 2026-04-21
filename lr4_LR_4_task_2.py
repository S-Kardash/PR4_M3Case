
import argparse
import warnings
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from utilities import visualize_classifier

def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Обробка дисбалансу класів'
    )
    parser.add_argument('--balance', action='store_true',
                        help='Враховувати дисбаланс класів')
    parser.add_argument('--ignore-warning', action='store_true',
                        help='Ігнорувати попередження про zero division')
    return parser

def save_input_plot(X, y, filename):
    class_0 = X[y == 0]
    class_1 = X[y == 1]

    plt.figure(figsize=(8, 6))
    plt.scatter(class_0[:, 0], class_0[:, 1], s=75, facecolors='white',
                edgecolors='black', linewidth=1, marker='o', label='Class-0')
    plt.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='white',
                edgecolors='black', linewidth=1, marker='s', label='Class-1')
    plt.title('Вхідні дані')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    args = build_arg_parser().parse_args()

    if args.ignore_warning:
        warnings.filterwarnings('ignore')

    input_file = 'data_imbalance.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1].astype(int)

    save_input_plot(X, y, 'LR_4_task_2_input.png')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5
    )

    params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
    if args.balance:
        classifier = ExtraTreesClassifier(class_weight='balanced', **params)
        suffix = 'balanced'
    else:
        classifier = ExtraTreesClassifier(**params)
        suffix = 'unbalanced'

    classifier.fit(X_train, y_train)

    visualize_classifier(
        classifier, X_train, y_train,
        title=f'Навчальна вибірка ({suffix})',
        save_path=f'LR_4_task_2_{suffix}_train.png'
    )
    visualize_classifier(
        classifier, X_test, y_test,
        title=f'Тестова вибірка ({suffix})',
        save_path=f'LR_4_task_2_{suffix}_test.png'
    )

    y_test_pred = classifier.predict(X_test)

    print('#' * 40)
    print(f'Режим: {suffix}')
    print(classification_report(
        y_test, y_test_pred,
        target_names=['Class-0', 'Class-1'],
        zero_division=0 if args.ignore_warning else 'warn'
    ))
    print('#' * 40)
