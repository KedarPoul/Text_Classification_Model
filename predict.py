import pickle
from preprocess import clean_text

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

while True:
    text = input("\nEnter message (or 'exit'): ")

    if text.lower() == "exit":
        break

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)

    print("🚨 Spam Message" if pred[0] == 1 else "✅ Ham Message")
