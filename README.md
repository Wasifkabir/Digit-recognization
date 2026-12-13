# Handwritten Digit Recognition (Multi-class Image Classification)

Recognises digits 0-9 from 8x8 grayscale images (1,797 samples, bundled with
scikit-learn, so no download needed).

## What it does
1. Plots sample images and makes a stratified 80/20 train/test split.
2. Compares KNN, SVM (RBF) and an MLP neural network (128-64 hidden units).
3. Tunes the SVM with `GridSearchCV` (C, gamma).
4. Reports per-class precision/recall, a confusion matrix, and shows misclassified images.
5. Visualises the classes with a 2D PCA projection and saves the trained model.

## Results (seed 42)
- Test accuracy: KNN 0.967, SVM 0.975, MLP 0.969
- Tuned SVM: ~0.98 test accuracy (CV ~0.983)

## Run
```bash
pip install -r requirements.txt
python train.py     # trains, prints metrics, saves plots + model to outputs/
python predict.py   # loads the saved model and predicts on the held-out test split
```

## Files
- `train.py`: full pipeline
- `predict.py`: inference demo on unseen test images
- `outputs/`: `samples.png`, `confusion_matrix.png`, `misclassified.png`, `pca.png`, `model_comparison.png`, `digits_svm.joblib`

## Ideas to extend
- Swap in the full MNIST (28x28) dataset and train a CNN with PyTorch/Keras.
- Add data augmentation (small rotations/shifts).
- Build a canvas web app where you draw a digit and the model predicts it.
