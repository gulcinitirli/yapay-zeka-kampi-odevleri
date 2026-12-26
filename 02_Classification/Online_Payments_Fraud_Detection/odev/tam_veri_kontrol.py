import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
d = pd.read_csv("paysim.csv", usecols=["type","amount","oldbalanceOrg","newbalanceOrig","isFraud"])
print("Satir sayisi:", len(d), "dolandiricilik:", int(d.isFraud.sum()), flush=True)
d["type"] = d["type"].map({"CASH_OUT":1,"PAYMENT":2,"CASH_IN":3,"TRANSFER":4,"DEBIT":5})
X = d[["type","amount","oldbalanceOrg","newbalanceOrig"]].to_numpy(); y = d["isFraud"].to_numpy()
Xe, Xt, ye, yt = train_test_split(X, y, test_size=0.10, random_state=42)
m = DecisionTreeClassifier().fit(Xe, ye); p = m.predict(Xt)
print("Test satiri:", len(yt), "test dolandiricilik:", int(yt.sum()))
print("Dogruluk:", accuracy_score(yt, p))
print("Precision:", round(precision_score(yt, p),4), "Recall:", round(recall_score(yt, p),4), "F1:", round(f1_score(yt, p),4))
print("Hepsine Fraud degil dersem dogruluk:", 1 - yt.mean())
print("Ornek tahmin [4, 9000.60, 9000.60, 0.0]:", m.predict([[4, 9000.60, 9000.60, 0.0]]))
