# AI-Software-Engineering-Week4

This project contains a small demo for **Bug Prediction** using TF-IDF + Logistic Regression on a synthetic GitHub Issues dataset.

Contents:
- notebook.ipynb : Reproducible Jupyter notebook
- data.csv : Synthetic dataset
- train_bug_model.py : Script to train the model
- bug_classifier.joblib : Saved trained model
- tfidf_vectorizer.joblib : Saved vectorizer
- screenshots/confusion_matrix.png : Confusion matrix
- report.pdf : A short PDF report summarizing the work

Run:
```
pip install -r requirements.txt
jupyter notebook notebook.ipynb
python train_bug_model.py
```
