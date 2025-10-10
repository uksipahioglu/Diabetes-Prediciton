import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
# %%
df = pd.read_csv("diabetes.csv")
# %%
df.isna().sum()
# %%
df.info()
# %%
df.describe()
# %%
columns_to_check = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
# %%
for col in columns_to_check:
    zero_count = (df[col]==0).sum()
    zero_percentage = 100*zero_count/len(df)
    print(f"{col}:{zero_count} %{zero_percentage:.2f})")
# %%
X = df.drop("Outcome",axis =1)
y = df["Outcome"]
# %%
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test  =train_test_split(X,y,test_size=0.2,random_state=15)
# %%
columns_to_fill = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
# %%
medians ={}
for col in columns_to_fill:
    median_values=X_train[X_train[col] != 0][col].median()
    medians[col] = median_values
    X_train[col]=X_train[col].replace(0,median_values)
  # %% 
for col in columns_to_fill:
    X_test[col]=X_test[col].replace(0,medians[col])
# %%
X_train.describe()
# %%
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# %%
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report,accuracy_score,confusion_matrix
# %%
ada = AdaBoostClassifier()
ada.fit(X_train,y_train)
y_pred = ada.predict(X_test)
# %%
print(classification_report( y_test, y_pred))
print(accuracy_score( y_test, y_pred))
print(confusion_matrix( y_test, y_pred))
# %%
#hyperparameter tuning
from sklearn.model_selection import GridSearchCV
# %%
adaboost_params = {
    "n_estimators": [50,70,100,120,150,200],
    "learning_rate": [0.0001,0.01,0.1,1,10],
}
# %%
grid = GridSearchCV(estimator= ada, param_grid=adaboost_params,cv = 3, verbose=1,n_jobs=-1)
grid.fit(X_train,y_train)
grid.best_params_
# %%
ada = AdaBoostClassifier(learning_rate=0.1,n_estimators=70)
ada.fit(X_train,y_train)
y_pred = ada.predict(X_test)
# %%
print(classification_report( y_test, y_pred))
print(accuracy_score( y_test, y_pred))
print(confusion_matrix( y_test, y_pred))
# %%
# Model Comparing
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
# %%
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "AdaBoost": AdaBoostClassifier(learning_rate=0.1, n_estimators=70),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}
# %%
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results.append([name, acc])
# %%
results_df = pd.DataFrame(results, columns=["Model", "Accuracy"]).sort_values(by="Accuracy", ascending=False)
print(results_df)

plt.figure(figsize=(10,5))
sns.barplot(x="Accuracy", y="Model", data=results_df)
plt.title("Model Comparison on Diabetes Dataset")
plt.show()
# %%










    
