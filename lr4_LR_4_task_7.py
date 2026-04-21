
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

if __name__ == '__main__':
    X = np.array([
        [2.1, 1.3], [1.3, 3.2], [2.9, 2.5], [2.7, 5.4],
        [3.8, 0.9], [7.3, 2.1], [4.2, 6.5], [3.8, 3.7],
        [5.7, 3.5], [6.1, 4.8], [5.2, 5.7], [4.9, 1.9]
    ])

    k = 3
    test_datapoint = np.array([[4.3, 2.7]])

    plt.figure(figsize=(8, 6))
    plt.title('Вхідні дані')
    plt.scatter(X[:, 0], X[:, 1], marker='o', s=75, color='black')
    plt.tight_layout()
    plt.savefig('LR_4_task_7_input.png', dpi=200, bbox_inches='tight')
    plt.close()

    knn_model = NearestNeighbors(n_neighbors=k, algorithm='ball_tree')
    knn_model.fit(X)
    distances, indices = knn_model.kneighbors(test_datapoint)

    print('Test datapoint:', test_datapoint[0])
    print('K nearest neighbors:')
    for rank, index in enumerate(indices[0], start=1):
        print(f'{rank}: {X[index]} distance={distances[0][rank - 1]:.4f}')

    plt.figure(figsize=(8, 6))
    plt.title('Найближчі сусіди та тестова точка')
    plt.scatter(X[:, 0], X[:, 1], marker='o', s=75, color='black', label='Input data')
    plt.scatter(test_datapoint[:, 0], test_datapoint[:, 1], marker='x', s=200, linewidths=3,
                color='black', label='Test point')
    plt.scatter(X[indices[0], 0], X[indices[0], 1], marker='o', s=150,
                facecolors='none', edgecolors='black', linewidths=2, label='Neighbors')
    plt.legend()
    plt.tight_layout()
    plt.savefig('LR_4_task_7_neighbors.png', dpi=200, bbox_inches='tight')
    plt.close()
