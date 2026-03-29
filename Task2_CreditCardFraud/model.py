import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "amount": [100, 2000, 150, 5000, 300, 7000],
    "transaction_type": [0, 1, 0, 1, 0, 1],
    "fraud": [0, 1, 0, 1, 0, 1]
}

df = pd.DataFrame(data)

# Features & target
X = df.drop("fraud", axis=1)
y = df["fraud"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Test transaction
test = pd.DataFrame([[3000, 1]], columns=["amount", "transaction_type"])
print("Prediction (1=Fraud, 0=Legit):", model.predict(test)[0])