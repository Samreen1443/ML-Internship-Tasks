import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "usage": [10, 200, 50, 300, 20, 400],
    "tenure": [1, 24, 6, 36, 2, 48],
    "churn": [1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Features & target
X = df.drop("churn", axis=1)
y = df["churn"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Test customer
test = pd.DataFrame([[25, 3]], columns=["usage", "tenure"])
print("Prediction (1=Churn, 0=Stay):", model.predict(test)[0])