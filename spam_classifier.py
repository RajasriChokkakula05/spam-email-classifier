# Step 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import re
from sklearn.metrics import confusion_matrix, classification_report
import pickle

# Step 2: Load Dataset
data = pd.read_csv("dataset/SMSSpamCollection", sep="\t", header=None, names=["label", "message"])
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

data['message'] = data['message'].apply(clean_text)

print("First 5 rows:")
print(data.head())

# Step 3: Convert labels to numbers
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Step 4: Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# Step 5: Convert text to numbers (TF-IDF)
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 6: Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Save the trained model
pickle.dump(model, open("spam_model.pkl", "wb"))

# Save the vectorizer
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model and Vectorizer saved successfully!")

# Step 7: Test the model
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 8: Predict custom message
while True:
    msg = input("\nEnter a message (or type 'exit'): ")

    if msg.lower() == "exit":
        break

    msg_tfidf = vectorizer.transform([msg])
    prediction = model.predict(msg_tfidf)

    if prediction[0] == 1:
        print("This is SPAM ❌")
    else:
        print("This is HAM ✅")