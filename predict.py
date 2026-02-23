import pickle
import re

# Load saved model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Same cleaning function used in training
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Spam Classifier Ready 🚀")

while True:
    msg = input("\nEnter message (or type 'exit'): ")

    if msg.lower() == "exit":
        print("Exiting...")
        break

    cleaned_msg = clean_text(msg)
    msg_tfidf = vectorizer.transform([cleaned_msg])
    prediction = model.predict(msg_tfidf)

    if prediction[0] == 1:
        print("Result: SPAM ❌")
    else:
        print("Result: HAM ✅")