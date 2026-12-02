import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
df= pd.read_csv("KDDTrain+.txt", header=None)
df= df.dropna()
X=df.drop([41, 42], axis=1)
y=(df[41] != "normal").astype(int)
X=pd.get_dummies(X)
X.columns=X.columns.astype(str)
X_train, X_test, y_train, y_test=train_test_split (X, y, test_size=0.2, random_state=42)
modell=RandomForestClassifier(n_estimators=100, random_state=42)
modell.fit(X_train, y_train)
becsles=modell.predict(X_test)
print("Kiértékelés: ")
print(classification_report(y_test, becsles))
matrix=confusion_matrix(y_test, becsles)
matrix_tabla=pd.DataFrame(
    matrix,index=["Valódi: Normál (0)", "Valódi: Támadás (1)"],
    columns=["Becslés: Normál (0)", "Becslés: Támadás (1)"],
    )
print("Konfúziós mátrix: ")
print(matrix_tabla)
