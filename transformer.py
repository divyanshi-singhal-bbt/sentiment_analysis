# ============================================================
# DAY 3 - Transformers + Stanford IMDB Dataset
# File: transformer_sentiment.py
# Tasks:
#   Task 1 - Load Stanford IMDB dataset (already downloaded)
#   Task 2 - Use pretrained BERT pipeline
#   Task 3 - Compare Rule-Based vs ML vs Transformer
# ============================================================

import os
import string
import pickle
import numpy as np
import pandas as pd
from transformers import pipeline

# ============================================================
# TASK 1 - Load Stanford IMDB Dataset
# ============================================================

print("=" * 65)
print("TASK 1 - Stanford IMDB Dataset")
print("=" * 65)
print()

# Your Stanford IMDB is already at data/imdb/aclImdb
IMDB_DIR = os.path.join("data", "imdb", "aclImdb")

def load_stanford_reviews(split="test", max_per_class=200):
    reviews, labels = [], []
    for label in ["pos", "neg"]:
        folder = os.path.join(IMDB_DIR, split, label)
        files  = sorted(os.listdir(folder))[:max_per_class]
        for fname in files:
            fpath = os.path.join(folder, fname)
            with open(fpath, 'r', encoding='utf-8') as f:
                text = f.read().replace('<br />', ' ').strip()
                reviews.append(text)
                labels.append("positive" if label == "pos" else "negative")
    return reviews, labels

reviews, true_labels = load_stanford_reviews(split="test", max_per_class=200)

print("Stanford IMDB Test Set Loaded")
print("Total reviews loaded  :", len(reviews))
print("Positive reviews      :", true_labels.count("positive"))
print("Negative reviews      :", true_labels.count("negative"))
print()

print("Sample Reviews from Stanford IMDB:")
print("-" * 65)
for i in range(3):
    print(f"[{true_labels[i].upper()}] {reviews[i][:200]}...")
    print()

# ============================================================
# TASK 2 - Load Pretrained BERT and Run Predictions
# ============================================================

print("=" * 65)
print("TASK 2 - Pretrained BERT Transformer")
print("=" * 65)
print()
print("Loading BERT model (downloads ~260MB on first run)...")

bert = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True,
    max_length=512
)

print("BERT model loaded successfully.")
print()

print("BERT Predictions on First 20 Stanford IMDB Reviews:")
print("-" * 75)
print(f"{'No.':<5} {'Actual':<12} {'BERT Pred':<12} {'Confidence':>11}  {'Result':<8}  Text")
print("-" * 75)

all_bert_preds = []

for i, review in enumerate(reviews):
    result    = bert(review[:512])[0]
    bert_pred = "positive" if result['label'] == "POSITIVE" else "negative"
    confidence = result['score']
    all_bert_preds.append(bert_pred)

    if i < 20:
        correct    = "OK" if bert_pred == true_labels[i] else "WRONG"
        short_text = reviews[i][:40].replace('\n', ' ')
        print(f"{i+1:<5} {true_labels[i]:<12} {bert_pred:<12} {confidence:>10.4f}  {correct:<8}  {short_text}...")

    if (i + 1) % 50 == 0:
        print(f"  -- Processed {i+1}/{len(reviews)} reviews...")

print()
bert_correct = sum(p == t for p, t in zip(all_bert_preds, true_labels))
print(f"BERT Accuracy on {len(reviews)} Stanford IMDB reviews: {bert_correct}/{len(reviews)} = {bert_correct/len(reviews)*100:.2f}%")
print()

# ============================================================
# TASK 3 - Compare Rule-Based vs ML vs Transformer
# ============================================================

print("=" * 65)
print("TASK 3 - Comparison: Rule-Based vs ML vs Transformer")
print("=" * 65)
print()

# -- Rule-Based from Day 1 -----------------------------------
positive_words = [
    "love","amazing","fantastic","great","excellent","perfect",
    "brilliant","superb","best","wonderful","enjoyed","incredible",
    "outstanding","magnificent","delightful","beautiful","impressive",
    "terrific","splendid","marvelous"
]
negative_words = [
    "hate","horrible","terrible","worst","bad","awful","poor",
    "disappointed","boring","useless","pathetic","dreadful",
    "disgusting","annoying","mediocre","dull","weak","pointless",
    "ridiculous","atrocious"
]

def rule_based(text):
    text_l = text.lower()
    score  = sum(1 for w in positive_words if w in text_l) - \
             sum(1 for w in negative_words if w in text_l)
    return "positive" if score > 0 else ("negative" if score < 0 else "neutral")

# -- ML Model from Day 2 -------------------------------------
with open('data/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
with open('data/ml_model.pkl', 'rb') as f:
    ml_model = pickle.load(f)

def ml_predict(text):
    vec = vectorizer.transform([text])
    return ml_model.predict(vec)[0]

# -- Run all three on same reviews ---------------------------
print("Running Rule-Based and ML on all reviews...")
rule_preds = [rule_based(r) for r in reviews]
ml_preds   = [ml_predict(r) for r in reviews]

rule_correct = sum(p == t for p, t in zip(rule_preds, true_labels))
ml_correct   = sum(p == t for p, t in zip(ml_preds,   true_labels))
bert_correct = sum(p == t for p, t in zip(all_bert_preds, true_labels))

print()
print("ACCURACY COMPARISON ON", len(reviews), "STANFORD IMDB REVIEWS")
print("-" * 55)
print(f"  Rule-Based Model   : {rule_correct:>3} / {len(reviews)}  =  {rule_correct/len(reviews)*100:.2f}%")
print(f"  ML Logistic Reg    : {ml_correct:>3} / {len(reviews)}  =  {ml_correct/len(reviews)*100:.2f}%")
print(f"  BERT Transformer   : {bert_correct:>3} / {len(reviews)}  =  {bert_correct/len(reviews)*100:.2f}%")
print()

# -- Side by side for first 30 reviews -----------------------
print("SIDE BY SIDE COMPARISON - FIRST 30 REVIEWS")
print("=" * 95)
print(f"{'No.':<5} {'Actual':<12} {'Rule':<14} {'ML':<14} {'BERT':<14} Text")
print("-" * 95)

for i in range(30):
    actual     = true_labels[i]
    rule_pred  = rule_preds[i]
    ml_pred    = ml_preds[i]
    bert_pred  = all_bert_preds[i]
    short_text = reviews[i][:30].replace('\n', ' ')

    rule_mark  = "OK" if rule_pred == actual else "X"
    ml_mark    = "OK" if ml_pred   == actual else "X"
    bert_mark  = "OK" if bert_pred == actual else "X"

    rule_col   = rule_pred + "(" + rule_mark + ")"
    ml_col     = ml_pred   + "(" + ml_mark   + ")"
    bert_col   = bert_pred + "(" + bert_mark + ")"

    print(f"{i+1:<5} {actual:<12} {rule_col:<14} {ml_col:<14} {bert_col:<14} {short_text}...")

print()

# -- Negation and context test -------------------------------
print("=" * 65)
print("CONTEXT AND NEGATION TEST")
print("=" * 65)
print()

tricky_sentences = [
    ("I thought it would be bad but it was amazing",     "positive"),
    ("Not bad at all I really enjoyed it",               "positive"),
    ("I am not happy with this at all",                  "negative"),
    ("It started great but ended horribly",              "negative"),
    ("The acting was terrible but the story was good",   "positive"),
    ("Could have been better but not the worst",         "negative"),
    ("I expected to hate it but loved every minute",     "positive"),
    ("Everyone said it was great but I found it boring", "negative"),
    ("Not the best film ever but worth watching once",   "positive"),
    ("Surprisingly good despite the bad reviews",        "positive"),
]

print(f"{'Sentence':<50} {'True':<12} {'Rule':<14} {'ML':<14} {'BERT':<14}")
print("-" * 105)

for sentence, true_label in tricky_sentences:
    rule_pred = rule_based(sentence)
    ml_pred   = ml_predict(sentence)
    bert_out  = bert(sentence)[0]
    bert_pred = "positive" if bert_out['label'] == "POSITIVE" else "negative"

    rule_mark = "OK" if rule_pred == true_label else "X"
    ml_mark   = "OK" if ml_pred   == true_label else "X"
    bert_mark = "OK" if bert_pred == true_label else "X"

    rule_col  = rule_pred + "(" + rule_mark + ")"
    ml_col    = ml_pred   + "(" + ml_mark   + ")"
    bert_col  = bert_pred + "(" + bert_mark + ")"

    short = sentence[:48]
    print(f"{short:<50} {true_label:<12} {rule_col:<14} {ml_col:<14} {bert_col:<14}")

print()

# -- Final Summary -------------------------------------------
print("=" * 65)
print("FINAL SUMMARY")
print("=" * 65)
print()
print(f"  {'Model':<22} {'Accuracy':>10}  {'Context Aware':>15}  {'Speed':>8}")
print("-" * 62)
print(f"  {'Rule-Based':<22} {rule_correct/len(reviews)*100:>9.1f}%  {'No':>15}  {'Fast':>8}")
print(f"  {'ML Logistic Reg':<22} {ml_correct/len(reviews)*100:>9.1f}%  {'Partial':>15}  {'Medium':>8}")
print(f"  {'BERT Transformer':<22} {bert_correct/len(reviews)*100:>9.1f}%  {'Yes':>15}  {'Slow':>8}")
print()
print("Lesson 1 : BERT understands full sentence context, not just individual words.")
print("Lesson 2 : Rule-based fails on negation. ML partially handles it. BERT handles it well.")
print("Lesson 3 : Higher accuracy comes at the cost of speed and compute.")
print()