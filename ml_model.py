# ============================================================
# DAY 2 - Task 3 + Task 4: Train Model + Evaluate
# File: ml_model.py
# ============================================================

import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, accuracy_score,
                             precision_score, recall_score, confusion_matrix)

# -- 1. Load saved TF-IDF data from tfidf_features.py --------
print("Loading TF-IDF feature matrices...")
with open('data/X_train_tfidf.pkl', 'rb') as f: X_train = pickle.load(f)
with open('data/X_test_tfidf.pkl',  'rb') as f: X_test  = pickle.load(f)
with open('data/y_train.pkl',       'rb') as f: y_train = pickle.load(f)
with open('data/y_test.pkl',        'rb') as f: y_test  = pickle.load(f)
with open('data/vectorizer.pkl',    'rb') as f: vectorizer = pickle.load(f)

print("Train matrix shape:", X_train.shape)
print("Test  matrix shape:", X_test.shape)
print()

# -- 2. Train Logistic Regression Model ----------------------
print("Training Logistic Regression model on 25000 reviews...")
print("This may take 1-2 minutes...")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print("Model trained successfully.")
print()

# -- 3. Make Predictions -------------------------------------
print("Making predictions on test set...")
y_pred       = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)
print("Predictions done.")
print()

# -- 4. Evaluation Metrics -----------------------------------
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label='positive')
recall    = recall_score(y_test, y_pred,    pos_label='positive')

print("=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print()

print("Full Classification Report:")
print("-" * 50)
print(classification_report(y_test, y_pred))

# -- 5. Confusion Matrix -------------------------------------
cm = confusion_matrix(y_test, y_pred, labels=['positive','negative'])
print("Confusion Matrix:")
print("-" * 40)
print(f"{'':20} {'Predicted POS':>15} {'Predicted NEG':>15}")
print(f"{'Actual POS':20} {cm[0][0]:>15} {cm[0][1]:>15}")
print(f"{'Actual NEG':20} {cm[1][0]:>15} {cm[1][1]:>15}")
print()

# -- 6. Show Predictions on First 30 Test Reviews ------------
test_df = pd.read_csv('data/imdb_test.csv')

print("=" * 80)
print("PREDICTIONS ON FIRST 30 TEST REVIEWS")
print("=" * 80)
print(f"{'No.':<5} {'Actual':<12} {'Predicted':<12} {'Confidence':>12}  Text (first 60 chars)")
print("-" * 80)

for i in range(30):
    actual    = y_test.iloc[i]
    predicted = y_pred[i]
    confidence = max(y_pred_proba[i])
    text      = test_df['text'].iloc[i][:60].replace('\n', ' ')
    correct   = "OK" if actual == predicted else "WRONG"
    print(f"{i+1:<5} {actual:<12} {predicted:<12} {confidence:>11.4f}  {text}... [{correct}]")

print()

# -- 7. Most Influential Words for Each Sentiment -------------
vocab    = vectorizer.get_feature_names_out()
coef     = model.coef_[0]
top_pos  = np.argsort(coef)[::-1][:20]
top_neg  = np.argsort(coef)[:20]

print("=" * 50)
print("TOP 20 WORDS THAT PREDICT POSITIVE SENTIMENT")
print("=" * 50)
print(f"{'Word':<25} {'Model Weight':>12}")
print("-" * 38)
for idx in top_pos:
    print(f"  {vocab[idx]:<23} {coef[idx]:>12.4f}")

print()
print("=" * 50)
print("TOP 20 WORDS THAT PREDICT NEGATIVE SENTIMENT")
print("=" * 50)
print(f"{'Word':<25} {'Model Weight':>12}")
print("-" * 38)
for idx in top_neg:
    print(f"  {vocab[idx]:<23} {coef[idx]:>12.4f}")

print()

# -- 8. Test on Your Own Sentences ---------------------------
print("=" * 60)
print("TEST ON CUSTOM SENTENCES")
print("=" * 60)

custom = [
    "I absolutely loved this movie, the acting was brilliant",
    "This was the worst film I have ever seen in my life",
    "It was okay, nothing special, just average",
    "I am not happy with this at all",
    "The plot was terrible but the visuals were stunning",
    "Completely disappointing from start to finish",
    "One of the best experiences I have had in a long time",
    "Not bad, but not great either",
]

custom_vec   = vectorizer.transform(custom)
custom_pred  = model.predict(custom_vec)
custom_proba = model.predict_proba(custom_vec)

print(f"{'Sentence':<55} {'Prediction':<12} {'Confidence':>10}")
print("-" * 80)
for sentence, pred, proba in zip(custom, custom_pred, custom_proba):
    conf  = max(proba)
    short = sentence[:53]
    print(f"{short:<55} {pred:<12} {conf:>10.4f}")

print()
print("Lesson: ML learns from 25000 examples and scores 85-88% accuracy.")
print("        It still fails on complex negation and sarcasm like 'not happy'.")
print("        Day 3 transformers will handle this using context awareness.")

# -- 9. Save Model -------------------------------------------
with open('data/ml_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print()
print("Model saved to data/ml_model.pkl. Day 2 complete.")