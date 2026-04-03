# ============================================================
# ENHANCED EMOTION DETECTION - Context Aware (Complete Version)
# File: emotion_enhanced.py
# Fixes : tears of joy, proud crying, complex mixed emotions,
#         sarcasm hints, cause-effect language understanding
# ============================================================

from transformers import pipeline

# ============================================================
# LOAD MODELS
# ============================================================

print("Loading emotion model (downloads ~300MB on first run)...")
emotion_pipeline = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=None
)

print("Loading sentiment model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    truncation=True
)

print("All models loaded successfully.")
print()

# ============================================================
# CONTEXT KEYWORD LISTS
# ============================================================

# Words that indicate physical/emotional reaction (ambiguous)
AMBIGUOUS_REACTION_WORDS = [
    "crying", "tears", "weeping", "sobbing", "breakdown",
    "broke down", "emotional", "overwhelmed", "speechless",
    "cannot speak", "could not speak", "trembling", "shaking",
    "heart is full", "choked up", "lost for words", "in shock",
    "cannot believe", "stunned", "frozen", "fell silent"
]

# Positive causes - when these appear, reaction is likely joyful
POSITIVE_CAUSE_WORDS = [
    # academic
    "topped", "topper", "first rank", "first place", "rank 1",
    "passed", "cleared", "qualified", "selected", "merit",
    "distinction", "scholarship", "admission", "accepted",
    "graduated", "graduation", "degree", "results came",
    # professional
    "promoted", "promotion", "hired", "got the job", "increment",
    "raise", "bonus", "award", "prize", "won", "victory",
    "achievement", "accomplished", "succeeded", "success",
    # personal / family
    "proud", "pride", "happy news", "good news", "great news",
    "baby", "born", "birth", "pregnant", "engaged", "proposal",
    "married", "wedding", "reunion", "came back", "returned",
    "recovered", "survived", "healed", "got better",
    # sports / competitions
    "gold medal", "silver medal", "championship", "tournament",
    "qualified for finals", "world cup", "scored", "hat trick",
    # general positive
    "dream came true", "finally made it", "long time coming",
    "never thought", "miracle", "blessing", "gift", "surprised",
    "unexpected good", "unbelievable achievement", "honor",
    "best in class", "excellent result", "outstanding performance"
]

# Negative causes - when these appear, reaction is likely sadness
NEGATIVE_CAUSE_WORDS = [
    # loss
    "died", "passed away", "death", "lost him", "lost her",
    "gone forever", "never coming back", "funeral", "buried",
    # failure
    "failed", "failure", "rejected", "denied", "did not make it",
    "missed", "lost the match", "lost the game", "eliminated",
    # health
    "cancer", "sick", "ill", "hospital", "surgery", "accident",
    "injured", "diagnosed", "terminal", "serious condition",
    # relationships
    "broke up", "breakup", "divorce", "cheated", "betrayed",
    "left me", "abandoned", "alone", "nobody cares",
    # professional
    "fired", "laid off", "terminated", "suspended", "expelled",
    # general negative
    "tragedy", "disaster", "nightmare", "worst day", "horrible day",
    "everything went wrong", "destroyed", "shattered", "hopeless"
]

# Sarcasm indicators
SARCASM_INDICATORS = [
    "oh great", "oh wonderful", "oh fantastic", "oh perfect",
    "just what i needed", "thanks a lot", "how lovely",
    "yeah right", "sure whatever", "as if", "wow amazing",
    "totally fine", "absolutely wonderful NOT",
    "what a great day", "love how", "love it when things go wrong"
]

# ============================================================
# CONTEXT DETECTION FUNCTION
# ============================================================

def detect_context(text):
    text_lower = text.lower()

    has_ambiguous    = any(word in text_lower for word in AMBIGUOUS_REACTION_WORDS)
    has_positive     = any(word in text_lower for word in POSITIVE_CAUSE_WORDS)
    has_negative     = any(word in text_lower for word in NEGATIVE_CAUSE_WORDS)
    has_sarcasm      = any(phrase in text_lower for phrase in SARCASM_INDICATORS)

    # Detect "because / since / after / when / as" cause-effect linking
    cause_connectors = ["because", "since", "after", "when", "as", "due to",
                        "owing to", "on account of", "now that", "seeing that"]
    has_cause_link   = any(conn in text_lower for conn in cause_connectors)

    return {
        "has_ambiguous":   has_ambiguous,
        "has_positive":    has_positive,
        "has_negative":    has_negative,
        "has_sarcasm":     has_sarcasm,
        "has_cause_link":  has_cause_link
    }

# ============================================================
# SENTENCE REWRITER
# ============================================================

def rewrite_sentence(text, context):
    has_ambiguous  = context["has_ambiguous"]
    has_positive   = context["has_positive"]
    has_negative   = context["has_negative"]
    has_sarcasm    = context["has_sarcasm"]

    # Case 1: Sarcasm detected
    if has_sarcasm:
        rewritten = (
            f"I am being sarcastic and actually very frustrated and annoyed. "
            f"Nothing is going well and I am unhappy. "
            f"Original: {text}"
        )
        return rewritten, "SARCASM DETECTED - rewriting as frustration/annoyance"

    # Case 2: Tears of joy - ambiguous reaction with positive cause only
    if has_ambiguous and has_positive and not has_negative:
        rewritten = (
            f"I am feeling immense joy, pride, happiness and gratitude. "
            f"I am so happy that I am overwhelmed with positive emotions. "
            f"These are happy tears caused by a wonderful achievement or good news. "
            f"I feel proud, excited and deeply grateful. "
            f"Original context: {text}"
        )
        return rewritten, "TEARS OF JOY - positive cause detected, rewriting as joy/pride"

    # Case 3: Genuine sadness - ambiguous reaction with negative cause only
    if has_ambiguous and has_negative and not has_positive:
        rewritten = (
            f"I am deeply sad, heartbroken, grieving and devastated. "
            f"I feel a profound sense of loss and sorrow. "
            f"Original context: {text}"
        )
        return rewritten, "GENUINE SADNESS - negative cause detected"

    # Case 4: Mixed emotion - both positive and negative causes
    if has_ambiguous and has_positive and has_negative:
        rewritten = (
            f"I have very complex mixed feelings. "
            f"I feel both happiness and sadness at the same time. "
            f"I am proud and joyful about some things but also grieving others. "
            f"Original context: {text}"
        )
        return rewritten, "MIXED EMOTION - both positive and negative causes found"

    # Case 5: Positive cause present but no ambiguous reaction word
    if has_positive and not has_negative:
        rewritten = (
            f"I feel very happy, proud and joyful about this achievement. "
            f"Original: {text}"
        )
        return rewritten, "POSITIVE CONTEXT - boosting positive signal"

    # Case 6: No special context found, pass original
    return text, "NO REWRITE NEEDED - passing original sentence"

# ============================================================
# DISPLAY HELPERS
# ============================================================

def emotion_bar(label, score, width=30):
    filled = int(score * width)
    bar    = "#" * filled + "-" * (width - filled)
    return f"  {label:<18} [{bar}] {score:.4f}"

def print_emotion_results(label, emotions_sorted, sentiment_result):
    print(f"  Sentiment  : {sentiment_result['label']} (confidence: {sentiment_result['score']:.4f})")
    print(f"  Top Emotion: {emotions_sorted[0]['label'].upper()} (confidence: {emotions_sorted[0]['score']:.4f})")
    print("  All 28 Emotions:")
    for e in emotions_sorted:
        print(emotion_bar(e['label'], e['score']))

# ============================================================
# MAIN ENHANCED ANALYSIS FUNCTION
# ============================================================

def analyze_enhanced(text):
    print()
    print("=" * 65)
    print(f"Input : {text}")
    print("=" * 65)

    # Step 1: Original model output
    original_emotions  = emotion_pipeline(text)[0]
    original_sorted    = sorted(original_emotions, key=lambda x: x['score'], reverse=True)
    original_sentiment = sentiment_pipeline(text)[0]

    print()
    print("ORIGINAL MODEL OUTPUT (no enhancement):")
    print("-" * 60)
    print_emotion_results("original", original_sorted, original_sentiment)

    # Step 2: Context detection
    context            = detect_context(text)
    rewritten, reason  = rewrite_sentence(text, context)

    print()
    print(f"CONTEXT DETECTION:")
    print(f"  Ambiguous reaction word found : {context['has_ambiguous']}")
    print(f"  Positive cause found          : {context['has_positive']}")
    print(f"  Negative cause found          : {context['has_negative']}")
    print(f"  Sarcasm indicator found       : {context['has_sarcasm']}")
    print(f"  Cause connector found         : {context['has_cause_link']}")
    print(f"  Decision                      : {reason}")

    if rewritten != text:
        print(f"  Rewritten sentence            : {rewritten[:130]}...")

    # Step 3: Enhanced model output
    enhanced_emotions  = emotion_pipeline(rewritten)[0]
    enhanced_sorted    = sorted(enhanced_emotions, key=lambda x: x['score'], reverse=True)
    enhanced_sentiment = sentiment_pipeline(rewritten)[0]

    print()
    print("ENHANCED MODEL OUTPUT (after context rewriting):")
    print("-" * 60)
    print_emotion_results("enhanced", enhanced_sorted, enhanced_sentiment)

    # Step 4: Verdict
    top_original = original_sorted[0]['label']
    top_enhanced = enhanced_sorted[0]['label']

    print()
    print("VERDICT:")
    print("-" * 60)
    if top_original != top_enhanced:
        print(f"  Base model predicted : {top_original.upper()}")
        print(f"  Enhanced model says  : {top_enhanced.upper()}")
        print(f"  Correction applied   : YES")
    else:
        print(f"  Both models agree    : {top_original.upper()}")
        print(f"  Correction applied   : NO - original was already correct")

    return top_enhanced

# ============================================================
# TEST 1 - YOUR ORIGINAL FAILING SENTENCE
# ============================================================

print("=" * 65)
print("TEST 1 - THE SENTENCE THAT FAILED IN BASE MODEL")
print("=" * 65)

analyze_enhanced("i am crying because my son has topped in his class")

# ============================================================
# TEST 2 - TEARS OF JOY SENTENCES
# ============================================================

print()
print("=" * 65)
print("TEST 2 - TEARS OF JOY SENTENCES")
print("=" * 65)

tears_of_joy = [
    "I am in tears because my daughter cleared her medical exam",
    "I am crying because I just won the championship",
    "She was sobbing with happiness when she saw her results",
    "I broke down emotionally when my son graduated",
    "He was in tears after his team won the world cup",
    "I am overwhelmed because I got the scholarship I always wanted",
    "She could not speak she was so proud of her child getting first rank",
    "I am crying because my sister finally recovered from cancer",
    "He broke down after his startup got funded after years of struggle",
    "I am speechless because my parents surprised me with the best gift",
]

for sentence in tears_of_joy:
    analyze_enhanced(sentence)

# ============================================================
# TEST 3 - GENUINE SADNESS SENTENCES
# ============================================================

print()
print("=" * 65)
print("TEST 3 - GENUINE SADNESS SENTENCES")
print("=" * 65)

sadness_sentences = [
    "I am crying because my mother passed away last night",
    "I am in tears because I failed my exam again",
    "She broke down after her husband filed for divorce",
    "He was sobbing after being fired from his job",
    "I am overwhelmed because everything went wrong today",
]

for sentence in sadness_sentences:
    analyze_enhanced(sentence)

# ============================================================
# TEST 4 - MIXED EMOTION SENTENCES
# ============================================================

print()
print("=" * 65)
print("TEST 4 - MIXED EMOTION SENTENCES")
print("=" * 65)

mixed_sentences = [
    "I am crying because my son topped but my father passed away the same day",
    "I am emotional because I won the award but my best friend was rejected",
    "She broke down because her graduation day was also the day her dog died",
]

for sentence in mixed_sentences:
    analyze_enhanced(sentence)

# ============================================================
# TEST 5 - SARCASM SENTENCES
# ============================================================

print()
print("=" * 65)
print("TEST 5 - SARCASM SENTENCES")
print("=" * 65)

sarcasm_sentences = [
    "Oh great another Monday with nothing going right",
    "Oh wonderful my flight got cancelled again just what I needed",
    "Thanks a lot for leaving me alone when I needed you most",
    "Yeah right like that is ever going to happen",
    "Oh fantastic the power went out right before my presentation",
]

for sentence in sarcasm_sentences:
    analyze_enhanced(sentence)

# ============================================================
# INTERACTIVE MODE
# ============================================================

print()
print("=" * 65)
print("INTERACTIVE MODE - Enhanced Context-Aware Emotion Detection")
print("Type 'quit' to exit")
print("=" * 65)
print()

while True:
    user_input = input("Enter a sentence: ").strip()

    if user_input.lower() == "quit":
        print("Exiting interactive mode. Day 4 complete.")
        break

    if user_input == "":
        print("Please enter a sentence.")
        continue

    analyze_enhanced(user_input)