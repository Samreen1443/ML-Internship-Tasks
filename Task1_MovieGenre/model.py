import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "plot": [
        "A love story between two people",
        "A spaceship travels to Mars",
        "A detective solves a murder case"
    ],
    "genre": ["Romance", "Sci-Fi", "Thriller"]
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["plot"])
y = df["genre"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Test with new input
test = vectorizer.transform(["A couple falls in love"])
print("Prediction:", model.predict(test)[0])