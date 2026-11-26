from fastapi.testclient import TestClient
from app import app
client=TestClient(app)
def test_health():
 r=client.get('/health'); assert r.status_code==200 and r.json()['model_loaded'] is True
def test_prediction():
 payload={'crop ID':'Wheat','soil_type':'Black Soil','Seedling Stage':'Germination','MOI':45,'temp':28,'humidity':65}
 r=client.post('/predict',json=payload); assert r.status_code==200
 assert r.json()['predicted_class'] in [0,1,2]
 assert r.json()['irrigation_status'] in ['No Irrigation','Irrigation Required','Other Condition']
