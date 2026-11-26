# Smart Crop Irrigation — ML + MLOps

## Quick start (API)
1. Create/activate a Python virtual environment.
2. `pip install -r requirements.txt`
3. `uvicorn app:app --reload`
4. Open http://127.0.0.1:8000/docs

## Web interface
`streamlit run streamlit_app.py`

## Retrain from data
The supplied dataset is in `data/cropdata.csv`. Run `python train.py` to compare models, tune the Decision Tree, evaluate a held-out split and overwrite the model artifact.

## Tests
`pytest -q`

## Docker
`docker build -t crop-irrigation-api .` then `docker run -p 8000:8000 crop-irrigation-api`.

## API sample
POST `/predict` JSON:
```json
{
  "crop ID": "Wheat",
  "soil_type": "Black Soil",
  "Seedling Stage": "Germination",
  "MOI": 45,
  "temp": 28,
  "humidity": 65
}
```
See `reports/PROJECT_REPORT.md` for methodology, measured results, limitations and next steps.
