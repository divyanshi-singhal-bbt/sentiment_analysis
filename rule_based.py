import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

# ── 1. Load Dataset ──────────────────────────────────────────
df = pd.read_csv('data/dataset.csv')
print(" Dataset Loaded:")
print(df)
print()

# ── 2. Text Preprocessing Function ───────────────────────────
def preprocess(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    return tokens

# Test preprocessing
sample = "I love this product!!!"
print(f" Input: {sample}")
print(f" After Preprocessing: {preprocess(sample)}")
print()

# ── 3. Rule-Based Classifier ──────────────────────────────────
positive_words = [
    "love", "amazing", "fantastic", "great", "excellent",
    "happy", "wonderful", "awesome", "best", "good",
    "perfect", "brilliant", "superb", "enjoy", "pleased"
]

negative_words = [
    "hate", "horrible", "terrible", "worst", "bad",
    "awful", "disgusting", "poor", "disappointed", "boring",
    "useless", "pathetic", "dreadful", "annoying", "ugly"
]

def rule_based_sentiment(text):
    tokens = preprocess(text)
    score = 0
    for word in tokens:
        if word in positive_words:
            score += 1
        elif word in negative_words:
            score -= 1
    if score > 0:
        return "positive"
    elif score < 0:
        return "negative"
    else:
        return "neutral"

# ── 4. Run on Dataset ─────────────────────────────────────────
print("Rule-Based Predictions:")
print("-" * 50)
df['predicted'] = df['text'].apply(rule_based_sentiment)
print(df[['text', 'label', 'predicted']])
print()

# ── 5. Demonstrate Failure Case ───────────────────────────────
fail_case = "I am not happy"
print(f"Failure Demo → Input: '{fail_case}'")
print(f"   Predicted: {rule_based_sentiment(fail_case)}  ← Should be NEGATIVE but rule-based gets it wrong!")
print()
print("Lesson: Rule-based systems don't understand context like negation ('not happy').")