# ============================================================
# DAY 2 - Task 2: Convert FULL Dataset to TF-IDF Features
# File: tfidf_features.py
# ============================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

# -- 1. Load Data --------------------------------------------
print("Loading training and test data...")
train_df = pd.read_csv('data/imdb_train.csv')
test_df  = pd.read_csv('data/imdb_test.csv')
print("Train size:", len(train_df))
print("Test size :", len(test_df))
print()

X_train = train_df['text']
y_train = train_df['sentiment']
X_test  = test_df['text']
y_test  = test_df['sentiment']

# -- 2. Apply TF-IDF -----------------------------------------
print("Converting entire dataset to TF-IDF vectors...")
vectorizer    = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print("Conversion done.")
print()

vocab = vectorizer.get_feature_names_out()

# -- 3. Show FULL TF-IDF table for first 20 reviews ----------
print("=" * 70)
print("TF-IDF SCORES - FIRST 20 REVIEWS (showing top 8 words per review)")
print("=" * 70)

for review_idx in range(20):
    vector       = X_train_tfidf[review_idx].toarray()[0]
    nonzero_idx  = vector.nonzero()[0]
    
    # sort by score descending
    sorted_idx   = nonzero_idx[np.argsort(vector[nonzero_idx])[::-1]]
    
    label        = y_train.iloc[review_idx]
    short_text   = X_train.iloc[review_idx][:60].replace('\n', ' ')
    
    print(f"\nReview {review_idx + 1} [{label.upper()}]")
    print(f"Text   : {short_text}...")
    print(f"{'Word':<25} {'TF-IDF Score':>15}")
    print("-" * 42)
    
    # show top 8 words for each review
    for idx in sorted_idx[:8]:
        print(f"  {vocab[idx]:<23} {vector[idx]:>15.4f}")

print()
print("=" * 70)

# -- 4. Full Matrix Summary ----------------------------------
print()
print("FULL MATRIX SUMMARY")
print("-" * 50)
print("Total reviews converted (train) :", X_train_tfidf.shape[0])
print("Total reviews converted (test)  :", X_test_tfidf.shape[0])
print("Vocabulary size (features)      :", X_train_tfidf.shape[1])
print("Total cells in matrix           :", X_train_tfidf.shape[0] * X_train_tfidf.shape[1])
print("Non-zero cells (actual scores)  :", X_train_tfidf.nnz)
print("Zero cells (sparse)             :", (X_train_tfidf.shape[0] * X_train_tfidf.shape[1]) - X_train_tfidf.nnz)
print()

# -- 5. Show TF-IDF as a readable DataFrame (first 20 reviews, top 20 words)
print("TF-IDF MATRIX AS TABLE (first 20 reviews x top 20 words):")
print("-" * 70)

# pick top 20 words by total score across all reviews
word_totals  = np.array(X_train_tfidf.sum(axis=0)).flatten()
top20_idx    = word_totals.argsort()[::-1][:20]
top20_words  = [vocab[i] for i in top20_idx]

rows = []
for i in range(20):
    vector = X_train_tfidf[i].toarray()[0]
    row    = {
        'review': f"R{i+1}[{y_train.iloc[i][:3].upper()}]",
        **{word: round(vector[idx], 3) for word, idx in zip(top20_words, top20_idx)}
    }
    rows.append(row)

tfidf_display_df = pd.DataFrame(rows).set_index('review')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)
pd.set_option('display.float_format', '{:.3f}'.format)
print(tfidf_display_df.to_string())
print()

# -- 6. Save everything for ml_model.py ----------------------
print("Saving all files to data/ folder...")
with open('data/vectorizer.pkl',    'wb') as f: pickle.dump(vectorizer,    f)
with open('data/X_train_tfidf.pkl', 'wb') as f: pickle.dump(X_train_tfidf, f)
with open('data/X_test_tfidf.pkl',  'wb') as f: pickle.dump(X_test_tfidf,  f)
with open('data/y_train.pkl',       'wb') as f: pickle.dump(y_train,        f)
with open('data/y_test.pkl',        'wb') as f: pickle.dump(y_test,         f)
print("All saved. Ready for ml_model.py")