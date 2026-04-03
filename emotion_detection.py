import pandas as pd
import numpy as np
from transformers import pipeline

# ============================================================
# TASK 1 - About the Dataset and 27 Emotions
# ============================================================

print("=" * 65)
print("TASK 1 - GoEmotions Dataset and 27 Emotion Categories")
print("=" * 65)
print()
print("Model  : j-hartmann/emotion-english-distilroberta-base")
print("Data   : Google GoEmotions - 58,000 Reddit comments")
print("Labels : 27 emotion categories + neutral")
print()

ALL_EMOTIONS = [
    "admiration", "amusement",  "anger",       "annoyance",
    "approval",   "caring",     "confusion",   "curiosity",
    "desire",     "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear",      "gratitude",
    "grief",      "joy",         "love",        "nervousness",
    "optimism",   "pride",       "realization", "relief",
    "remorse",    "sadness",     "surprise",    "neutral"
]

print(f"Total emotion categories: {len(ALL_EMOTIONS)}")
print()
print(f"{'No.':<5} {'Emotion':<20}   {'No.':<5} {'Emotion':<20}")
print("-" * 55)
half = len(ALL_EMOTIONS) // 2
for i in range(half):
    left  = ALL_EMOTIONS[i]
    right = ALL_EMOTIONS[i + half] if i + half < len(ALL_EMOTIONS) else ""
    print(f"{i+1:<5} {left:<20}   {i+half+1:<5} {right:<20}")

print()

# ============================================================
# TASK 2 - Load Fine-Tuned Emotion Model
# ============================================================

print("=" * 65)
print("TASK 2 - Loading Fine-Tuned Emotion Model")
print("=" * 65)
print()
print("Loading model (downloads ~300MB on first run)...")

emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

print("Emotion model loaded successfully.")
print()

# helper to get sorted emotions
def get_emotions(text):
    results = emotion_pipeline(text)[0]
    return sorted(results, key=lambda x: x['score'], reverse=True)

# helper to display a bar chart in terminal
def emotion_bar(label, score, width=28):
    filled = int(score * width)
    bar    = "#" * filled + "-" * (width - filled)
    return f"  {label:<18} [{bar}] {score:.4f}"

# ============================================================
# TASK 3 - Multi-Emotion Detection on 30 Sentences
# ============================================================

print("=" * 65)
print("TASK 3 - Emotion Detection on 30 Different Sentences")
print("=" * 65)

test_sentences = [
    "I am so proud of what I have accomplished today",
    "I feel nervous and scared about the exam tomorrow",
    "This is absolutely disgusting I cannot believe it",
    "Thank you so much you really saved me today",
    "I don't know what to think about this anymore",
    "I miss them so much it hurts every single day",
    "Wow I did not expect that at all what a surprise",
    "I love spending time with my family and friends",
    "I feel relieved that the whole thing is finally over",
    "I am so curious about how this whole process works",
    "That was so funny I laughed for a long time",
    "I feel so embarrassed about what happened yesterday",
    "I am really annoyed that nobody told me about this",
    "I feel so grateful for everything you have done",
    "I am devastated I cannot stop crying right now",
    "This is the most exciting news I have heard all year",
    "I feel confused and lost and I do not know what to do",
    "I regret every single decision I made that day",
    "I feel hopeful that things will get better soon",
    "I am disgusted by the way they treated those people",
    "I feel so much joy when I see my children smile",
    "I am angry and I want someone to be held responsible",
    "I feel a deep sense of admiration for her courage",
    "I am disappointed that you let me down again",
    "I feel desire and longing for a better life",
    "I feel disapproval towards what the government did",
    "I am in grief after losing someone so close to me",
    "I feel a strong sense of relief after hearing the news",
    "I am filled with amusement watching this old cartoon",
    "I feel caring and warmth when I help other people",
]

for idx, sentence in enumerate(test_sentences):
    print()
    print(f"Sentence {idx+1}: {sentence}")
    print("-" * 60)
    emotions = get_emotions(sentence)

    # show all 28 emotions with bar
    for e in emotions:
        print(emotion_bar(e['label'], e['score']))

    top = emotions[0]
    print(f"  --> Top Emotion: {top['label'].upper()} (confidence: {top['score']:.4f})")

print()

# ============================================================
# TASK 4 - Emotion vs Sentiment Side by Side
# ============================================================

print("=" * 65)
print("TASK 4 - Emotion vs Sentiment Comparison")
print("=" * 65)
print()

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True
)

comparison_sentences = [
    ("I feel nervous about tomorrow",                   "negative"),
    ("I miss you so much it hurts",                     "negative"),
    ("Wow I cannot believe I actually won",             "positive"),
    ("I am grateful for everything you did",            "positive"),
    ("I feel empty lost and completely alone",          "negative"),
    ("I regret saying those words to you",              "negative"),
    ("I feel proud of how far I have come",             "positive"),
    ("I am so confused I do not know what to do",       "negative"),
    ("I feel relieved it is all over now",              "positive"),
    ("I am disgusted by this behavior",                 "negative"),
    ("I feel curious and excited about this",           "positive"),
    ("I am filled with grief and sadness today",        "negative"),
    ("I feel amusement watching this happen",           "positive"),
    ("I am annoyed that no one listened to me",         "negative"),
    ("I feel caring and love for everyone here",        "positive"),
]

print(f"{'No.':<5} {'Sentence':<45} {'Sentiment':>10} {'Top Emotion':>16} {'Conf':>7}")
print("-" * 88)

emotion_overrides_sentiment = 0

for i, (sentence, expected_sent) in enumerate(comparison_sentences):
    sent_result  = sentiment_pipeline(sentence)[0]
    sent_label   = sent_result['label'].capitalize()
    sent_conf    = sent_result['score']

    emo_results  = get_emotions(sentence)
    top_emotion  = emo_results[0]['label']
    emo_conf     = emo_results[0]['score']

    # check if emotion gives more info than just pos/neg
    positive_emotions = ["joy","love","gratitude","admiration","amusement",
                         "excitement","pride","relief","optimism","approval","caring"]
    negative_emotions = ["anger","sadness","fear","disgust","grief","remorse",
                         "disappointment","disapproval","annoyance","embarrassment","nervousness"]

    nuance = ""
    if sent_label == "Positive" and top_emotion in negative_emotions:
        nuance = "<-- emotion reveals hidden negativity"
        emotion_overrides_sentiment += 1
    elif sent_label == "Negative" and top_emotion in positive_emotions:
        nuance = "<-- emotion reveals hidden positivity"
        emotion_overrides_sentiment += 1

    short = sentence[:43]
    print(f"{i+1:<5} {short:<45} {sent_label:>10} {top_emotion:>16} {emo_conf:>7.4f}  {nuance}")

print()
print(f"Cases where emotion reveals more than sentiment: {emotion_overrides_sentiment}/{len(comparison_sentences)}")
print()

# -- Full emotion breakdown for 5 interesting cases ----------
print("=" * 65)
print("FULL EMOTION BREAKDOWN - 5 INTERESTING CASES")
print("=" * 65)

interesting = [
    "I miss you so much it hurts",
    "I cannot believe I actually won",
    "I feel nervous but also excited about this",
    "I am proud but also scared of failing",
    "I feel relief mixed with sadness that it ended",
]

for sentence in interesting:
    print()
    print(f"Sentence : {sentence}")
    print("-" * 60)
    sent_result = sentiment_pipeline(sentence)[0]
    print(f"Sentiment: {sent_result['label']} (conf: {sent_result['score']:.4f})")
    print("Emotions :")
    for e in get_emotions(sentence):
        print(emotion_bar(e['label'], e['score']))

print()

# -- Final stats and lesson ----------------------------------
print("=" * 65)
print("DAY 4 SUMMARY")
print("=" * 65)
print()
print(f"  Total emotions this model can detect : {len(ALL_EMOTIONS)}")
print(f"  Sentences tested                     : {len(test_sentences)}")
print(f"  Comparison sentences                 : {len(comparison_sentences)}")
print()
print("Lesson 1 : Sentiment is binary - Positive or Negative.")
print("Lesson 2 : Emotion is a spectrum of 28 human feelings.")
print("Lesson 3 : 'I miss you' scores POSITIVE in sentiment but SADNESS in emotion.")
print("Lesson 4 : 'I am nervous' scores NEGATIVE in sentiment but NERVOUSNESS in emotion.")
print("Lesson 5 : Emotion models give far richer insight into human language.")
print()
# ============================================================
# INTERACTIVE MODE - Type any sentence and see emotions live
# ============================================================

print("=" * 65)
print("INTERACTIVE MODE - Type any sentence to analyze")
print("Type 'quit' to exit")
print("=" * 65)
print()

while True:
    user_input = input("Enter a sentence: ").strip()

    if user_input.lower() == 'quit':
        print("Exiting interactive mode.")
        break

    if user_input == "":
        print("Please enter something.")
        continue

    # Sentiment
    sent_result = sentiment_pipeline(user_input)[0]
    sent_label  = sent_result['label'].capitalize()
    sent_conf   = sent_result['score']

    # Emotions
    emotions    = get_emotions(user_input)
    top_emotion = emotions[0]

    print()
    print(f"  Sentiment : {sent_label} (confidence: {sent_conf:.4f})")
    print(f"  Top Emotion: {top_emotion['label'].upper()} (confidence: {top_emotion['score']:.4f})")
    print()
    print("  All Emotions:")
    for e in emotions:
        print(emotion_bar(e['label'], e['score']))
    print()