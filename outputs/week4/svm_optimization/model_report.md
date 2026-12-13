# SVM Optimization — Practice Set Results

- Dataset: scikit-learn Wine (178 samples, 13 features)
- Baseline 5-fold CV accuracy: **0.9862 ± 0.0169**
- Best GridSearchCV accuracy: **0.9931**
- Held-out test accuracy: **0.9444**
- Best parameters: `{'svc__C': 10, 'svc__gamma': 'scale', 'svc__kernel': 'rbf'}`
- Save/reload prediction verified: **True**

A stratified 80/20 split is used. Cross-validation and GridSearchCV operate only on the training partition; the test partition is reserved for final evaluation. The scaler is inside the Pipeline to prevent preprocessing leakage.
