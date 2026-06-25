import pandas as pd
import nltk
import re
import pickle 

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Download NLTK resources
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load dataset
df = pd.read_csv("dataset/twitter_training.csv", header=None)

# Add column names
df.columns = ["ID", "Entity", "Sentiment", "Tweet"]

# Remove Irrelevant rows
df = df[df["Sentiment"] != "Irrelevant"]

# Remove rows with missing tweets
df = df.dropna(subset=["Tweet"])

print("Dataset Shape After Cleaning:")
print(df.shape)

# Initialize stopwords and lemmatizer
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Text preprocessing function
def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', ' ', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Tokenization
    words = word_tokenize(text)

    # Stopword removal + Lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Create cleaned tweet column
df["Clean_Tweet"] = df["Tweet"].apply(clean_text)

# Remove empty cleaned tweets
df = df[df["Clean_Tweet"].str.strip() != ""]

print("\nDataset Shape After Removing Empty Tweets:")
print(df.shape)

print("\nSample Preprocessing Results:\n")
print(df[["Tweet", "Clean_Tweet", "Sentiment"]].sample(10))

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=10000)

X = tfidf.fit_transform(df["Clean_Tweet"])

y = df["Sentiment"]

print("\nTF-IDF Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)

print("\nTraining Model...")
model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:")
print(f"{accuracy*100:.2f}%")

# Detailed performance
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Evaluation Metrics Data

precision, recall, f1, _ = precision_recall_fscore_support(
    y_test,
    y_pred,
    labels=model.classes_
)

metrics_df = pd.DataFrame({
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1
}, index=model.classes_)

print("\nEvaluation Metrics:")
print(metrics_df)

# ==========================
# SENTIMENT-WISE EVALUATION GRAPH
# ==========================

ax = metrics_df.plot(
    kind="bar",
    figsize=(10,6),
    color=["#00BFFF", "#FFD700", "#32CD32"]
)

plt.title(
    "Sentiment-wise Evaluation Metrics",
    fontsize=14,
    fontweight="bold"
)

plt.xlabel("Sentiment")
plt.ylabel("Score")

plt.ylim(0,1)

plt.grid(axis="y", linestyle="--", alpha=0.5)

# Add values on bars

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f")

plt.tight_layout()

plt.savefig("evaluation_metrics.png")

plt.close()

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Display Confusion Matrix
# Display Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(cmap="YlGnBu")

plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")

# Save Model
pickle.dump(model, open("sentiment_model.pkl", "wb"))

# Save TF-IDF Vectorizer
pickle.dump(tfidf, open("tfidf_vectorizer.pkl", "wb"))

