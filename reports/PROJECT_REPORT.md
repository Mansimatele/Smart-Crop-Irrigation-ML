# Smart Crop Irrigation Prediction Using Machine Learning and MLOps

## 1. Problem statement
Irrigation decisions based on fixed schedules or manual observation can lead to excess water use or insufficient watering. This project trains a multiclass classifier to predict the irrigation class from crop, soil, growth-stage and environmental inputs.

## 2. Dataset
The supplied dataset contains **16,411 rows** and 7 columns (6 input features and target `result`). After removing 128 duplicate rows, 16,283 labelled records remain. Missing values before cleaning: 0.

Features: `crop ID`, `soil_type`, `Seedling Stage`, `MOI`, `temp`, `humidity`. Target: `result` with classes 0 (No Irrigation), 1 (Irrigation Required), and 2 (Other Condition).

## 3. Preprocessing and EDA
- Removed exact duplicate rows.
- Converted numeric columns to numeric types and excluded rows without a target.
- Built a scikit-learn `ColumnTransformer` pipeline: most-frequent imputation and one-hot encoding for categorical fields; median imputation and standard scaling for numeric fields. The supplied data has no missing values, but imputers make the pipeline robust to future records.
- Used an 80:20 stratified train-test split (`random_state=42`).
- `OneHotEncoder(handle_unknown='ignore')` permits previously unseen category labels at inference time.

See `reports/figures/` for target distribution, numerical feature distributions, model comparison and confusion matrix.

## 4. Model training and selection
Compared Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors and Support Vector Machine. Weighted precision, recall and F1 are reported alongside accuracy to account for class imbalance.

### Initial held-out comparison

| model               |   accuracy |   precision_weighted |   recall_weighted |   f1_weighted |
|:--------------------|-----------:|---------------------:|------------------:|--------------:|
| Decision Tree       |     0.9960 |               0.9960 |            0.9960 |        0.9960 |
| Random Forest       |     0.9917 |               0.9916 |            0.9917 |        0.9915 |
| SVM                 |     0.9543 |               0.9527 |            0.9543 |        0.9526 |
| KNN                 |     0.9466 |               0.9473 |            0.9466 |        0.9461 |
| Logistic Regression |     0.8235 |               0.7747 |            0.8235 |        0.7968 |

A Decision Tree was selected for tuning based on the initial comparison. Grid search used 5-fold stratified cross-validation and weighted F1 scoring. Search space: criterion (gini/entropy), max depth (None/8/12/16/20/25), minimum split (2/5/10), and minimum leaf (1/2/4).

Best parameters: `{"model__criterion": "entropy", "model__max_depth": null, "model__min_samples_leaf": 2, "model__min_samples_split": 2}`.

## 5. Final hold-out evaluation

- Accuracy: **99.5088%**
- Weighted precision: **99.5052%**
- Weighted recall: **99.5088%**
- Weighted F1: **99.5057%**
- Best 5-fold CV weighted F1: **99.2349%**

Classification report:
```text
              precision    recall  f1-score   support

           0       1.00      1.00      1.00      1787
           1       1.00      1.00      1.00      1246
           2       0.98      0.95      0.96       224

    accuracy                           1.00      3257
   macro avg       0.99      0.98      0.99      3257
weighted avg       1.00      1.00      1.00      3257
```

The reported test metrics are measured on a held-out 20% test partition. The deployable pipeline is subsequently refitted on all deduplicated labelled records.

## 6. Deployment
The project includes a FastAPI REST service with `/health`, `/metadata`, and `/predict` endpoints, an interactive Streamlit interface, and a Dockerfile. The preprocessing and classifier are packaged together in `artifacts/irrigation_model.joblib`, ensuring the same transformations are applied at inference.

### Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000/docs` for interactive API testing. For the UI, run `streamlit run streamlit_app.py`.

### Docker
```bash
docker build -t crop-irrigation-api .
docker run -p 8000:8000 crop-irrigation-api
```

## 7. Testing
Run `pytest -q` to check API health and a sample prediction. Also test `/docs` manually with representative feature combinations and invalid ranges.

## 8. MLOps and future improvements
This deliverable establishes a reproducible training pipeline, a versioned model artifact and metadata, API inference, container configuration and smoke tests. A production MLOps extension should add dataset/model version tracking (for example MLflow), automated CI/CD, request logging, drift monitoring, scheduled retraining and rollback. These services are documented as extension points; they are not falsely represented as already connected.

## 9. Limitations and responsible use
The dataset's provenance, collection protocol, label-generation logic and field validation details were not included with the upload. Consequently, high test accuracy does not establish real-world agronomic reliability. The dataset may contain strong regularities or synthetic patterns. Before using predictions to operate an irrigation pump, validate on independent field data across seasons, crops, soil conditions and sensor devices; calibrate thresholds with an agronomist; add fail-safe pump controls and human override. Class 2 is retained as the dataset's label and should be clarified with the dataset owner before operational use.

## 10. Conclusion
A complete local machine-learning workflow has been implemented: data cleaning, preprocessing, EDA, model comparison, cross-validated hyperparameter tuning, hold-out evaluation, serialized inference pipeline, REST API, UI and container setup. The model is ready for local demonstration and further validation, not yet claimed as a publicly hosted production service.
