import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

df = pd.read_csv("water_potability.csv")

#handling missing values
df = df.fillna(df.median())

def handle_outlier(col):
    Q1 = col.quantile(0.25)
    Q3 = col.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return np.clip(col, lower, upper)

for col in ['ph','Hardness','Solids','Chloramines','Sulfate','Conductivity','Organic_carbon','Trihalomethanes','Turbidity']:
    df[col] = handle_outlier(df[col])

log_col = 'Solids'
df[log_col] = np.log(df[log_col]+1)

X = df.drop('Potability', axis=1)
y = df['Potability']

preprocessor = Pipeline(
    [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

#svc model
svc_clf = SVC(
    probability=True, 
    kernel='rbf',
    gamma='scale', 
    C=10
    ) 

svc_pipeline = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('model',svc_clf)

     ]

  )

#train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
svc_pipeline.fit(X_train,y_train)

#Evaluation
y_pred = svc_pipeline.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

#save
with open("water_portability_pipeline.pkl", "wb") as f:
    pickle.dump(svc_pipeline, f)

print("✅ SVC pipeline saved as water_portability_pipeline.pkl")