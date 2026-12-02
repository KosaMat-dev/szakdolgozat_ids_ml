import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
beolvasas =pd.read_csv("Field Names.csv", header=None)[0].tolist()
oszlopok = beolvasas + ["label", "difficulty"]
train_tabla=pd.read_csv("KDDTrain+.txt",names=oszlopok)
test_tabla=pd.read_csv("KDDTest+.txt", names=oszlopok)
y_train = (train_tabla["label"] != "normal").astype(int)
x_train =train_tabla.drop(columns=["label", "difficulty"])
y_test=(test_tabla["label"] != "normal").astype(int)
x_test=test_tabla.drop(columns=["label", "difficulty"])
tipus_oszlop= ["protocol_type", "service", "flag"]
atalakit= ColumnTransformer(transformers=[("tipus", OneHotEncoder(),tipus_oszlop)],
remainder="passthrough"
)
x_train_atalakitva=atalakit.fit_transform(x_train)
x_test_atalakitva=atalakit.transform(x_test)
modell =RandomForestClassifier(n_estimators=100, random_state=42)
modell.fit(x_train_atalakitva, y_train)
y_pred=modell.predict(x_test_atalakitva)
print("Kiértékelés: ")
print(classification_report(y_test, y_pred, digits=4))
matrix=confusion_matrix(y_test, y_pred)
matrix_tabla=pd.DataFrame(
    matrix,index=["Valódi: Normál (0)", "Valódi: Támadás (1)"],
    columns=["Becslés: Normál (0)", "Becslés: Támadás (1)"],
    )
print("Konfúziós mátrix: ")
print(matrix_tabla)
