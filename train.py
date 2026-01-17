import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from preprocess import clean_text

# Load dataset
data = pd.read_csv("data/spam.csv", encoding="latin-1")
data = data[["v1", "v2"]]
data.columns = ["label", "text"]

# Encode labels
data["label"] = data["label"].map({"ham": 0, "spam": 1})

# Clean text
data["text"] = data["text"].apply(clean_text)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

# Improved TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)

# Train SVM
model = LinearSVC()
model.fit(X_train_vec, y_train)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Improved model training completed")
