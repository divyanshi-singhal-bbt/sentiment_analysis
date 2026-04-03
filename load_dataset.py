from datasets import load_dataset
import pandas as pd

# ── Load IMDB dataset (downloads ~80MB on first run) ─────────
print("Loading IMDB dataset... (may take a minute on first run)")
dataset = load_dataset("imdb")

print("Dataset loaded!\n")

# ── Explore the structure ─────────────────────────────────────
print("Dataset Structure:")
print(dataset)
print()

# ── Split into train and test ─────────────────────────────────
train_data = dataset['train']
test_data  = dataset['test']

print(f"Training samples : {len(train_data)}")
print(f"Testing  samples : {len(test_data)}")
print()

# ── Look at a few examples ────────────────────────────────────
print("Sample Reviews:")
print("-" * 60)
for i in range(3):
    label = "POSITIVE" if train_data[i]['label'] == 1 else "NEGATIVE"
    text  = train_data[i]['text'][:200]
    print(f"[{label}] {text}...")
    print()

# ── Convert to pandas for easier viewing ─────────────────────
train_df = pd.DataFrame(train_data)
test_df  = pd.DataFrame(test_data)

# Map 0 → negative, 1 → positive
train_df['sentiment'] = train_df['label'].map({0: 'negative', 1: 'positive'})
test_df['sentiment']  = test_df['label'].map({0: 'negative', 1: 'positive'})

print("Label Distribution (Training set):")
print(train_df['sentiment'].value_counts())
print()
print("Label Distribution (Test set):")
print(test_df['sentiment'].value_counts())
print()

# ── Save to CSV for use in next tasks ─────────────────────────
print("Saving to data/imdb_train.csv and data/imdb_test.csv ...")
train_df[['text','sentiment']].to_csv('data/imdb_train.csv', index=False)
test_df[['text','sentiment']].to_csv('data/imdb_test.csv',  index=False)
print("Saved! Ready for Task 2.")