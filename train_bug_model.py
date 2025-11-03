"""
AI in Software Engineering - Bug Prediction Demo
This script trains a TF-IDF + LogisticRegression classifier on a small dataset.
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load
df = pd.read_csv('data.csv')
df['text'] = df['title'] + ' ' + df['body']
df['is_bug'] = (df['label']=='bug').astype(int)
X = df['text']
y = df['is_bug']
vec = TfidfVectorizer(ngram_range=(1,2), max_features=500)
Xv = vec.fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(Xv, y, test_size=0.3, random_state=42)
model = LogisticRegression()
model.fit(Xtr, ytr)
print('Accuracy:', accuracy_score(yte, model.predict(Xte)))
print('\nClassification report:')
print(classification_report(yte, model.predict(Xte), zero_division=0))
