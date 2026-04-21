
import numpy as np
import matplotlib.pyplot as plt

def visualize_classifier(classifier, X, y, title='Classifier', save_path=None, show=False, mesh_step_size=0.02):
    min_x, max_x = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    min_y, max_y = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    x_vals, y_vals = np.meshgrid(
        np.arange(min_x, max_x, mesh_step_size),
        np.arange(min_y, max_y, mesh_step_size)
    )

    output = classifier.predict(np.c_[x_vals.ravel(), y_vals.ravel()])
    output = output.reshape(x_vals.shape)

    plt.figure(figsize=(8, 6))
    plt.pcolormesh(x_vals, y_vals, output, cmap=plt.cm.gray, shading='auto')
    plt.scatter(
        X[:, 0], X[:, 1],
        c=y,
        s=75,
        edgecolors='black',
        linewidth=1,
        cmap=plt.cm.Paired
    )

    plt.xlim(x_vals.min(), x_vals.max())
    plt.ylim(y_vals.min(), y_vals.max())
    plt.xticks(np.arange(int(np.floor(X[:, 0].min() - 1)), int(np.ceil(X[:, 0].max() + 1)), 1.0))
    plt.yticks(np.arange(int(np.floor(X[:, 1].min() - 1)), int(np.ceil(X[:, 1].max() + 1)), 1.0))
    plt.title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()

def save_current_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
