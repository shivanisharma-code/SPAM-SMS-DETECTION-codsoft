import os
import pandas as pd
import numpy as np
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


# Download latest version
path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")

print("Dataset path:", path)

# List files
print(os.listdir(path))

file_path = os.path.join(path, "spam.csv")

df = pd.read_csv(file_path, encoding='latin-1')

df.head()

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df.head()

df['label'] = df['label'].map({'ham':0, 'spam':1})

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

nb_pred = nb_model.predict(X_test_tfidf)

svm_model = LinearSVC()
svm_model.fit(X_train_tfidf, y_train)

svm_pred = svm_model.predict(X_test_tfidf)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_tfidf, y_train)

lr_pred = lr_model.predict(X_test_tfidf)

print("Naive Bayes Accuracy:",
      accuracy_score(y_test, nb_pred))

print("Logistic Regression Accuracy:",
      accuracy_score(y_test, lr_pred))

print("SVM Accuracy:",
      accuracy_score(y_test, svm_pred))

print(classification_report(y_test, svm_pred))

def predict_sms(message):
    message_vector = tfidf.transform([message])
    prediction = svm_model.predict(message_vector)[0]

    if prediction == 1:
        return "Spam"
    else:
        return "Legitimate"

print(predict_sms("Congratulations! You have won ₹10,000. Call now!"))
print(predict_sms("Are we meeting at 6 PM today?"))


import pickle

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(svm_model, f)

# Save TF-IDF vectorizer
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("Model saved successfully!")