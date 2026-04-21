
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.neighbors import KNeighborsClassifier

if __name__ == '__main__':
    input_file = 'data.txt'
    data = np.loadtxt(input_file, delimiter=',')
    X, y = data[:, :-1], data[:, -1].astype(int)

    mapper = {0: 'o', 1: 's', 2: '^', 3: 'x'}

    plt.figure(figsize=(8, 6))
    for class_value in sorted(np.unique(y)):
        plt.scatter(
            X[y == class_value, 0],
            X[y == class_value, 1],
            marker=mapper[class_value],
            s=75,
            label=f'Class-{class_value}'
        )
    plt.title('Вхідні дані')
    plt.legend()
    plt.tight_layout()
    plt.savefig('LR_4_task_8_input.png', dpi=200, bbox_inches='tight')
    plt.close()

    num_neighbors = 12
    step_size = 0.02

    classifier = KNeighborsClassifier(n_neighbors=num_neighbors, weights='distance')
    classifier.fit(X, y)

    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    x_values, y_values = np.meshgrid(
        np.arange(x_min, x_max, step_size),
        np.arange(y_min, y_max, step_size)
    )

    output = classifier.predict(np.c_[x_values.ravel(), y_values.ravel()])
    output = output.reshape(x_values.shape)

    cmap_light = ListedColormap(['#f2f2f2', '#d9d9d9', '#bdbdbd', '#969696'])
    plt.figure(figsize=(8, 6))
    plt.pcolormesh(x_values, y_values, output, cmap=cmap_light, shading='auto')
    for class_value in sorted(np.unique(y)):
        plt.scatter(
            X[y == class_value, 0],
            X[y == class_value, 1],
            marker=mapper[class_value],
            s=75,
            edgecolors='black',
            label=f'Class-{class_value}'
        )
    plt.xlim(x_values.min(), x_values.max())
    plt.ylim(y_values.min(), y_values.max())
    plt.title('Межі класифікації kNN')
    plt.legend()
    plt.tight_layout()
    plt.savefig('LR_4_task_8_boundaries.png', dpi=200, bbox_inches='tight')
    plt.close()

    test_datapoint = np.array([[5.1, 3.6]])
    neighbors_distances, neighbors_indices = classifier.kneighbors(test_datapoint)

    predicted_class = classifier.predict(test_datapoint)[0]
    print('Test point:', test_datapoint[0])
    print('Predicted class:', int(predicted_class))
    print('Neighbors:')
    for rank, index in enumerate(neighbors_indices[0], start=1):
        print(f'{rank}: {X[index]} class={int(y[index])} distance={neighbors_distances[0][rank - 1]:.4f}')

    plt.figure(figsize=(8, 6))
    for class_value in sorted(np.unique(y)):
        plt.scatter(
            X[y == class_value, 0],
            X[y == class_value, 1],
            marker=mapper[class_value],
            s=75,
            label=f'Class-{class_value}'
        )
    plt.scatter(test_datapoint[:, 0], test_datapoint[:, 1], marker='*', s=250, color='red',
                label='Test point')
    plt.scatter(X[neighbors_indices[0], 0], X[neighbors_indices[0], 1],
                s=180, facecolors='none', edgecolors='black', linewidths=2, label='Neighbors')
    plt.title('Тестова точка та найближчі сусіди')
    plt.legend()
    plt.tight_layout()
    plt.savefig('LR_4_task_8_test_point.png', dpi=200, bbox_inches='tight')
    plt.close()
