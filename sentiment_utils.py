import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import pandas as pd

# ---------------------- NLTK Vader Setup ----------------------
nltk.download("vader_lexicon")
sia = SentimentIntensityAnalyzer()

# ---------------------- BERT Sentiment Pipeline ----------------------
bert_model = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# ---------------------- Toxicity Pipeline ----------------------
toxicity_model = pipeline(
    "text-classification",
    model="unitary/toxic-bert"
)

# ---------------------- Functions ----------------------
def vader_sentiment(comments):
    """Return DataFrame with 'Comment' and 'Sentiment' using VADER"""
    results = []
    for comment in comments:
        score = sia.polarity_scores(comment)["compound"]
        if score >= 0.05:
            sentiment = "Positive"
        elif score <= -0.05:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        results.append({"Comment": comment, "Sentiment": sentiment})
    return pd.DataFrame(results)


def bert_sentiment(comments):
    """Return DataFrame with 'Comment' and 'Sentiment' using BERT
       Truncates long comments to first 512 tokens to prevent errors
    """
    truncated_comments = [c[:512] for c in comments]  # truncate to 512 chars/tokens
    results = bert_model(truncated_comments)
    
    df = pd.DataFrame()
    df["Comment"] = comments  # keep full comment
    # BERT labels are like '1 star', '2 stars', etc.
    mapping = {
        '1 star': 'Negative',
        '2 stars': 'Negative',
        '3 stars': 'Neutral',
        '4 stars': 'Positive',
        '5 stars': 'Positive'
    }
    df["Sentiment"] = [mapping.get(res['label'], 'Neutral') for res in results]
    return df


def detect_toxicity(comments):
    """Return DataFrame with 'Comment' and 'Toxicity' labels"""
    results = toxicity_model(comments)
    df = pd.DataFrame()
    df["Comment"] = comments
    df["Toxicity"] = [res['label'] for res in results]
    return df