import os
import sys
import logging
import pickle
import re
import pandas as pd
import numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'model_inference.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Preprocessing helpers
lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english'))
except Exception:
    logging.getLogger("nltk").setLevel(logging.ERROR)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    stop_words = set(stopwords.words('english'))

def clean_custom_text(text):
    """
    NLP cleaning for inference text, matching training preprocessing pipeline.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'<[^>]*>', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    tokens = word_tokenize(text)
    
    cleaned = []
    for token in tokens:
        if token not in stop_words and len(token) > 1:
            lemma = lemmatizer.lemmatize(token)
            cleaned.append(lemma)
            
    return " ".join(cleaned)

def predict_tweet_sentiment(text, models_dir):
    """
    Predicts sentiment class and probabilities for custom input text.
    """
    vectorizer_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
    model_path = os.path.join(models_dir, 'logistic_regression_model.pkl')
    
    if not os.path.exists(vectorizer_path) or not os.path.exists(model_path):
        raise FileNotFoundError("Classifier models or TF-IDF Vectorizer pickle was not found.")
        
    # Load pickles
    with open(vectorizer_path, 'rb') as f:
        tfidf = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    # Preprocess text
    cleaned_text = clean_custom_text(text)
    logger.info(f"Raw Input: \"{text}\"")
    logger.info(f"Cleaned Text: \"{cleaned_text}\"")
    
    if cleaned_text == "":
        logger.warning("Cleaned text is empty after filtering stopwords and punctuation.")
        
    # Transform
    text_trans = tfidf.transform([cleaned_text])
    
    # Predict
    pred_class = model.predict(text_trans)[0]
    pred_probs = model.predict_proba(text_trans)[0]
    classes = model.classes_
    
    # Compile probabilities dict
    prob_dict = {classes[i]: round(float(pred_probs[i]), 4) for i in range(len(classes))}
    
    result = {
        'prediction': pred_class,
        'probabilities': prob_dict
    }
    
    logger.info(f"Result: {pred_class} | Probabilities: {prob_dict}\n")
    return result

def main():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, '..', 'models')
        
        # Test Demo Cases
        demo_1 = "This game is absolutely amazing! The graphics are beautiful and I love the gameplay! #BestGameEver"
        demo_2 = "Worst customer service. I hate the new update, it keeps crashing my app. Extremely disappointed. @company"
        demo_3 = "The company released its quarterly report today. The stock price remained stable."
        
        print("\n=== RUNNING SENTIMENT ANALYSIS DEMO 1: POSITIVE FEEDBACK ===")
        res1 = predict_tweet_sentiment(demo_1, models_dir)
        print(f"Prediction: {res1['prediction']}")
        print(f"Probabilities: {res1['probabilities']}")
        
        print("\n=== RUNNING SENTIMENT ANALYSIS DEMO 2: NEGATIVE FEEDBACK ===")
        res2 = predict_tweet_sentiment(demo_2, models_dir)
        print(f"Prediction: {res2['prediction']}")
        print(f"Probabilities: {res2['probabilities']}")
        
        print("\n=== RUNNING SENTIMENT ANALYSIS DEMO 3: NEUTRAL STATEMENT ===")
        res3 = predict_tweet_sentiment(demo_3, models_dir)
        print(f"Prediction: {res3['prediction']}")
        print(f"Probabilities: {res3['probabilities']}")
        print()
        
    except Exception as e:
        logger.error(f"Inference demo failed: {e}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    main()
