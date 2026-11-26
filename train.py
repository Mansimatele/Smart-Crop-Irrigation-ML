"""Reproducible training, comparison, tuning and evaluation for irrigation classification."""
from pathlib import Path
import json, joblib, pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.base import clone

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'cropdata.csv'
OUT=ROOT/'artifacts'; OUT.mkdir(exist_ok=True)
df=pd.read_csv(DATA)
required=['crop ID','soil_type','Seedling Stage','MOI','temp','humidity','result']
df=df[required].copy().drop_duplicates()
for c in ['MOI','temp','humidity','result']: df[c]=pd.to_numeric(df[c],errors='coerce')
df=df.dropna(subset=['result']); df['result']=df['result'].astype(int)
X=df.drop(columns='result'); y=df['result']
cat=X.select_dtypes(include='object').columns.tolist(); num=X.select_dtypes(exclude='object').columns.tolist()
prep=ColumnTransformer([('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat),('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
models={'Logistic Regression':LogisticRegression(max_iter=2000),'Decision Tree':DecisionTreeClassifier(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=300,random_state=42,n_jobs=2),'KNN':KNeighborsClassifier(),'SVM':SVC()}
rows=[]
for name,est in models.items():
 p=Pipeline([('prep',clone(prep)),('model',est)]).fit(Xtr,ytr); pred=p.predict(Xte)
 rows.append({'model':name,'accuracy':accuracy_score(yte,pred),'precision_weighted':precision_score(yte,pred,average='weighted'),'recall_weighted':recall_score(yte,pred,average='weighted'),'f1_weighted':f1_score(yte,pred,average='weighted')})
print(pd.DataFrame(rows).sort_values('f1_weighted',ascending=False).to_string(index=False))
p=Pipeline([('prep',clone(prep)),('model',DecisionTreeClassifier(random_state=42))])
grid={'model__criterion':['gini','entropy'],'model__max_depth':[None,8,12,16,20,25],'model__min_samples_split':[2,5,10],'model__min_samples_leaf':[1,2,4]}
gs=GridSearchCV(p,grid,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1_weighted',n_jobs=2).fit(Xtr,ytr)
pred=gs.predict(Xte)
metrics={'accuracy':accuracy_score(yte,pred),'precision_weighted':precision_score(yte,pred,average='weighted'),'recall_weighted':recall_score(yte,pred,average='weighted'),'f1_weighted':f1_score(yte,pred,average='weighted'),'cv_best_f1_weighted':gs.best_score_,'best_params':gs.best_params_}
print('Best parameters:',gs.best_params_); print(classification_report(yte,pred)); print(metrics)
joblib.dump(clone(gs.best_estimator_).fit(X,y),OUT/'irrigation_model.joblib')
(OUT/'model_metadata.json').write_text(json.dumps({'features':list(X.columns),'target':'result','metrics_holdout':metrics,'class_labels':{'0':'No Irrigation','1':'Irrigation Required','2':'Other Condition'}},indent=2))
