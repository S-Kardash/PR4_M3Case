
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from utilities import visualize_classifier

def build_arg_parser():
    parser = argparse.ArgumentParser(
        description='Класифікація на основі випадкових та гранично випадкових лісів'
    )
    parser.add_argument(
        '--classifier-type',
        dest='classifier_type',
        required=True,
        choices=['rf', 'erf'],
        help="Тип класифікатора: 'rf' або 'erf'"
    )
    return parser

def save_input_plot(X, y, filename):
    class_0 = X[y == 0]
    class_1 = X[y == 1]
    class_2 = X[y == 2]

    plt.figure(figsize=(8, 6))
    plt.scatter(class_0[:, 0], class_0[:, 1], s=75, facecolors='white',
                edgecolors='black', linewidth=1, marker='s', label='Class-0')
    plt.scatter(class_1[:, 0], class_1[:, 1], s=75, facecolors='white',
                edgecolors='black', linewidth=1, marker='o', label='Class-1')
    plt.scatter(class_2[:, 0], class_2[:, 1], s=75, facecolors='white',
                edgecolors='black', linewidth=1, marker='^', label='Class-2')
    plt.title('Вхідні дані')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    classifier_type = args.classifier_type

    input_file = 'data_random_forests.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1].astype(int)

    save_input_plot(X, y, 'LR_4_task_1_input.png')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=5
    )

    params = {'n_estimators': 100, 'max_depth': 4, 'random_state': 0}
    if classifier_type == 'rf':
        classifier = RandomForestClassifier(**params)
    else:
        classifier = ExtraTreesClassifier(**params)

    classifier.fit(X_train, y_train)

    visualize_classifier(
        classifier, X_train, y_train,
        title=f"Навчальна вибірка ({classifier_type})",
        save_path=f'LR_4_task_1_{classifier_type}_train.png'
    )
    visualize_classifier(
        classifier, X_test, y_test,
        title=f"Тестова вибірка ({classifier_type})",
        save_path=f'LR_4_task_1_{classifier_type}_test.png'
    )

    y_train_pred = classifier.predict(X_train)
    y_test_pred = classifier.predict(X_test)

    class_names = ['Class-0', 'Class-1', 'Class-2']
    print('#' * 40)
    print(f'Класифікатор: {classifier_type}')
    print('\nClassifier performance on training dataset\n')
    print(classification_report(y_train, y_train_pred, target_names=class_names))
    print('#' * 40)
    print('\nClassifier performance on test dataset\n')
    print(classification_report(y_test, y_test_pred, target_names=class_names))
    print('#' * 40)

    test_datapoints = np.array([[5, 5], [3, 6], [6, 4], [7, 2], [4, 4], [5, 2]])

    print('\nConfidence measure:')
    for datapoint in test_datapoints:
        probabilities = classifier.predict_proba([datapoint])[0]
        predicted_class = 'Class-' + str(np.argmax(probabilities))
        print(f'\nDatapoint: {datapoint}')
        print(f'Predicted class: {predicted_class}')
        print(f'Probabilities: {probabilities}')

    visualize_classifier(
        classifier, test_datapoints, np.zeros(len(test_datapoints), dtype=int),
        title=f'Тестові точки ({classifier_type})',
        save_path=f'LR_4_task_1_{classifier_type}_confidence.png'
    )
