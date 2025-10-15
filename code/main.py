# imporing Libraries ----------------------------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# reading data ----------------------------------
df = pd.read_csv('../data/healthcare-dataset-stroke-data.csv')

# data preprocessing ----------------------------
df.dropna(inplace=True)
df.drop(["id"], axis=1, inplace=True)

# fixing imbalance data -------------------------
non_stroke=df.loc[df.stroke==0].sample(df.loc[df.stroke==1].shape[0],random_state=1)
stroke=df.loc[df.stroke==1]
frames = [stroke,non_stroke]
result = pd.concat(frames)
result.sample(frac=1,random_state=1)
result.head()

# feature selection --------------------------------
X= result.drop(columns=["stroke","gender","hypertension","heart_disease",'ever_married','work_type','Residence_type','smoking_status'])
y= result['stroke']
X_train,X_test,y_train,y_test= train_test_split(X, y, test_size=0.2, random_state=0)


# Decision Tree Classification -------------------------------
dt=DecisionTreeClassifier(max_depth=3, random_state=0)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
y_pred_train = dt.predict(X_train)

# Decision Tree Accuracy ---------------------------------------
train_accuracy = accuracy_score(y_pred_train, y_train)
test_accuracy = accuracy_score(y_pred, y_test) 

print("Decision Tree :")
print(f"dt accuracy train:\t {round(train_accuracy,2)}")
print('dt accuracy test:\t', round(test_accuracy,2))


# K-Nearest Neighbors -----------------------------------
scaler = StandardScaler()
scaler = scaler.fit(X_train)
X_train_scaler = scaler.transform(X_train)
X_test_scaler = scaler.transform(X_test)

knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaler, y_train)

y_pred_test= knn.predict(X_test_scaler)
y_pred_train = knn.predict(X_train_scaler)

test_accuracy = accuracy_score(y_test, y_pred_test)
train_accuracy = accuracy_score(y_train, y_pred_train)
print("K-Nearest Neighbors: ")
print(f"accuracy test:\t {round(test_accuracy,2)}")
print(f"accuracy train:\t {round(train_accuracy,2)}")
