# Predict Obesity — Comparing 5 Classifiers, Tuning the Best, Serving It with Flask

![Predict Obesity](predict-obesity.svg)

An end-to-end machine learning project that predicts obesity levels from eating habits and physical condition — comparing five classifiers, tuning the top three with grid search, and serving the winner behind a small Flask API.

## What it does

Given a person's data (age, height, weight, eating habits, physical activity, transport and more), the project predicts their obesity level (`NObeyesdad`, 7 classes from the UCI Obesity Estimation dataset). It cleans and encodes the data, trains five models, tunes the best ones, saves the winner, and exposes it as a `POST /predict` endpoint.

## How it works

**1. Data.** The UCI "Estimation of Obesity Levels Based on Eating Habits and Physical Condition" dataset (UCI id 544), fetched with `ucimlrepo`.

**2. Cleaning and encoding.** Duplicates are dropped; numeric gaps are filled with the mean and categorical gaps with the most frequent value (`SimpleImputer`); categorical columns are label-encoded and the multi-class `MTRANS` (transport) column is one-hot encoded. The fitted imputer and encoder are saved (`cat_imputer.pkl`, `label_encoder_gender.pkl`).

**3. Scaling and split.** Features are standardized (`StandardScaler`) and split 80/20 with stratification on the target, so every obesity class is represented in both sets.

**4. Model comparison.** Five classifiers are compared with 5-fold stratified cross-validation: Logistic Regression, KNN, SVM, Random Forest and XGBoost. The notebook's own summary of the run: Random Forest ~94%, XGBoost ~97%, SVM ~85% mean accuracy.

**5. Hyperparameter tuning.** `GridSearchCV` tunes the top three — Random Forest (`n_estimators`, `max_depth`, `min_samples_split`), SVM (`C`, `kernel`, `gamma`) and XGBoost (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `gamma`, `reg_lambda`) — and reports confusion matrices and classification reports on the test set for the tuned SVM and the tuned XGBoost.

**6. Saving and serving.** The chosen model, the scaler and the feature-column list are saved (`best_model.pkl`, `scaler.pkl`, `feature_columns.pkl`). A prediction demo loads them and classifies a sample input, and a Flask app serves `POST /predict`, taking a JSON `{"features": [...]}` and returning `{"prediction": <class>}`.

## How to run it

Open `Predict_Obesity.ipynb` in Google Colab (or Jupyter) and run the cells top to bottom. It installs `ucimlrepo` (plus `scikit-learn`, `xgboost`, `pandas`, `joblib`, `flask`). `Predict_Obesity.py` is the same code as a plain Python file — the notebook exported — for running outside a notebook. To serve the API, run the Flask section (`python Predict_Obesity.py` after training, or the app cells) and POST to `http://localhost:5000/predict`.

## Notes

- The model saved as `best_model.pkl` is the **tuned SVM** (`grid_svm.best_estimator_`) — the notebook picks it explicitly, even though XGBoost's cross-validation accuracy was higher in the comparison. The Random Forest line is commented out in the code. If you want the highest-scoring model served, swap in `grid_xgb.best_estimator_`.
- The saved `.pkl` artifacts are generated when the notebook runs; they are not checked in here, so run the notebook once before using the Flask app or the prediction demo.

## Origin

This project was split out of the [shilpathota/AI_ML](https://github.com/shilpathota/AI_ML) collection, where it lived as `Predict_Obesity.ipynb` (with `Predict_Obesity.py` alongside it).
