## Logistic Regression (Algorithmic vs Scikit‑Learn)

### Overview
This repo contains two Jupyter notebooks demonstrating binary logistic regression on a 2D synthetic dataset:
- `LogisticRegressionAlgorithmic.ipynb`: Implements logistic regression from scratch using NumPy and gradient descent.
- `LogisticRegressionScikit.ipynb`: Uses `sklearn.linear_model.LogisticRegression` to fit the same problem.

Both notebooks generate the data, standardize features, train a classifier, evaluate metrics, and visualize the decision boundary.

### Files
- `LogisticRegressionAlgorithmic.ipynb`: Custom `sigmoid`, gradient descent training loop, predictions, metrics, and plots.
- `LogisticRegressionScikit.ipynb`: Scikit‑learn pipeline with `StandardScaler` and `LogisticRegression`, metrics, and plots.

### Environment
- Python 3.9+
- Jupyter Notebook or JupyterLab
- Dependencies:
  - `numpy`
  - `matplotlib`
  - `scikit-learn`

Install dependencies:
```bash
pip install numpy matplotlib scikit-learn jupyter
```

### How to run
1. Launch Jupyter:
```bash
jupyter notebook
```
2. Open either notebook and run all cells (Kernel → Restart & Run All).

### What each notebook does
- **Algorithmic (from scratch):**
  - Builds logistic regression with weights and bias, optimized via gradient descent.
  - Logs (optional) cross‑entropy loss during training.
  - Evaluates accuracy, ROC AUC (currently using hard predictions), and the confusion matrix.
  - Visualizes the probability field and 0.5 decision contour.

- **Scikit‑Learn:**
  - Trains `LogisticRegression` (L2 regularization by default) on standardized data.
  - Evaluates accuracy, ROC AUC (using predicted probabilities), and the confusion matrix.
  - Visualizes the probability field and decision contour.

### Results (example on provided split)
- Both approaches achieve similar accuracy (~0.88) and the same confusion matrix on the sample run.
- ROC AUC differs because the algorithmic notebook computes AUC on hard labels; computing AUC on probabilities (recommended) yields a more comparable, typically higher score.

### Comparison and notes
- The scikit‑learn model includes L2 regularization by default, which often improves ranking performance (ROC AUC).
- For apples‑to‑apples ROC AUC, compute it on predicted probabilities in both notebooks.
- To remove a Matplotlib warning in the scikit notebook, change `plt.contour(..., color="k", linewidth=0.5)` to `plt.contour(..., colors="k", linewidths=0.5)`.
- Potential enhancements for the algorithmic version:
  - Add L2 regularization and/or early stopping.
  - Compute ROC AUC on `predict_proba` for fair comparison.

### Reproducibility
- Data and splits are seeded (`random_state=42`). If you change randomness or solver settings, you may see slightly different metrics and contours.

### License
This project is open source and available under the MIT License.


