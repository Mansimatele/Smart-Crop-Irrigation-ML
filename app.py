from pathlib import Path
import json, joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'artifacts'/'irrigation_model.joblib'
META_PATH=ROOT/'artifacts'/'model_metadata.json'
if not MODEL_PATH.exists(): raise RuntimeError('Model artifact missing. Run: python train.py')
model=joblib.load(MODEL_PATH)
metadata=json.loads(META_PATH.read_text())
LABELS={'0':'No Irrigation','1':'Irrigation Required','2':'Other Condition'}
app=FastAPI(title='Smart Crop Irrigation Prediction API',version='1.0.0',description='Predicts irrigation requirement class from crop and environmental inputs.')
class IrrigationInput(BaseModel):
    crop_ID: str = Field(alias='crop ID', examples=['Wheat'])
    soil_type: str = Field(examples=['Black Soil'])
    seedling_stage: str = Field(alias='Seedling Stage', examples=['Germination'])
    MOI: float = Field(ge=1,le=100,description='Soil moisture index')
    temp: float = Field(ge=-10,le=60,description='Ambient temperature in Celsius')
    humidity: float = Field(ge=0,le=100,description='Relative humidity percentage')
    class Config: populate_by_name=True

@app.get('/')
def root(): return {'message':'Smart Crop Irrigation Prediction API','docs':'/docs','health':'/health'}
@app.get('/health')
def health(): return {'status':'ok','model_loaded':True,'model':'Decision Tree pipeline'}
@app.get('/metadata')
def get_metadata(): return metadata
@app.post('/predict')
def predict(payload:IrrigationInput):
    try:
        row=pd.DataFrame([{'crop ID':payload.crop_ID,'soil_type':payload.soil_type,'Seedling Stage':payload.seedling_stage,'MOI':payload.MOI,'temp':payload.temp,'humidity':payload.humidity}])
        prediction=int(model.predict(row)[0])
        confidence=None
        if hasattr(model,'predict_proba'):
            probs=model.predict_proba(row)[0]
            confidence=float(max(probs))
        return {'predicted_class':prediction,'irrigation_status':LABELS.get(str(prediction),'Unknown'),'confidence':confidence,'note':'Model output is a decision-support prediction, not a substitute for field validation.'}
    except Exception as exc:
        raise HTTPException(status_code=400,detail=f'Prediction failed: {exc}')
