"""Project 2: Handwritten Digit Recognition (10-class image classification).

Uses the 8x8 digits dataset bundled with scikit-learn. Compares KNN, SVM and an
MLP neural network, then evaluates the best one and saves plots + model.
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 42


def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    print(f"Dataset: {X.shape[0]} images, {X.shape[1]} pixels (8x8), 10 classes")

    # Sample images
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for ax, img, label in zip(axes.ravel(), digits.images, y):
        ax.imshow(img, cmap="gray_r")
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle("Sample digits")
    fig.tight_layout()
    fig.savefig(OUT / "samples.png", dpi=150)
    plt.close(fig)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    models = {
        "KNN": Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=3))]),
        "SVM (RBF)": Pipeline([("scale", StandardScaler()), ("clf", SVC(random_state=SEED))]),
        "MLP": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=SEED)),
            ]
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = acc
        print(f"{name:10s} test accuracy = {acc:.4f}")

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(results.keys(), results.values(), color=["#4c72b0", "#55a868", "#c44e52"])
    ax.set_ylim(0.9, 1.0)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(OUT / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Tune the SVM
    grid = GridSearchCV(
        models["SVM (RBF)"],
        {"clf__C": [1, 10, 50], "clf__gamma": ["scale", 0.005, 0.001]},
        cv=5,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    print("Best SVM params:", grid.best_params_, f"(CV acc {grid.best_score_:.4f})")

    pred = best.predict(X_test)
    print("\nTuned SVM test results")
    print(classification_report(y_test, pred))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion matrix (tuned SVM)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Show misclassified images
    wrong = np.where(pred != y_test)[0][:10]
    if len(wrong):
        fig, axes = plt.subplots(1, len(wrong), figsize=(1.4 * len(wrong), 2))
        axes = np.atleast_1d(axes)
        for ax, i in zip(axes, wrong):
            ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
            ax.set_title(f"T:{y_test[i]} P:{pred[i]}", fontsize=8)
            ax.axis("off")
        fig.suptitle("Misclassified (T=true, P=predicted)", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / "misclassified.png", dpi=150)
        plt.close(fig)

    # 2D PCA view of the classes
    pca = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(pca[:, 0], pca[:, 1], c=y, cmap="tab10", s=8)
    ax.legend(*sc.legend_elements(), title="Digit", loc="best", fontsize=7, ncol=2)
    ax.set_title("PCA projection of digits")
    fig.tight_layout()
    fig.savefig(OUT / "pca.png", dpi=150)
    plt.close(fig)

    joblib.dump(best, OUT / "digits_svm.joblib")
    print(f"\nSaved model and plots to {OUT}")


if __name__ == "__main__":
    main()
