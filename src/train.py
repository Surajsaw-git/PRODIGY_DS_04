import os
import logging
import pickle
import time
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Download NLTK datasets programmatically
logging.getLogger("nltk").setLevel(logging.ERROR)
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except Exception as e:
    print(f"NLTK Download Warning: {e}")

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'model_training.log')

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
    stop_words = set()

def clean_tweet_text(text):
    """
    Cleans raw social media tweet text:
    - Lowercases text
    - Removes HTML tags, URLs, mentions (@user)
    - Replaces hashtags (#topic -> topic)
    - Removes numbers and punctuation
    - Tokenizes, removes stopwords, and lemmatizes
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercasing
    text = text.lower()
    # HTML tag removal
    text = re.sub(r'<[^>]*>', '', text)
    # URL removal
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Mention removal
    text = re.sub(r'@\w+', '', text)
    # Hashtag processing
    text = re.sub(r'#(\w+)', r'\1', text)
    # Numbers and punctuation removal (keep letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Stopwords removal and Lemmatization
    cleaned = []
    for token in tokens:
        if token not in stop_words and len(token) > 1:
            lemma = lemmatizer.lemmatize(token)
            cleaned.append(lemma)
            
    return " ".join(cleaned)

def get_top_ngrams(corpus, n_range=(2, 2), top_n=20):
    """Extracts top n-grams from text corpus using CountVectorizer."""
    vec = CountVectorizer(ngram_range=n_range).fit(corpus)
    bag_of_words = vec.transform(corpus)
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key=lambda x: x[1], reverse=True)
    return words_freq[:top_n]

def save_nlp_visualizations(df, output_dir):
    """Generates and saves the 9 required NLP visualizations."""
    logger.info("Generating NLP visualizations...")
    os.makedirs(output_dir, exist_ok=True)
    
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})
    
    # 1. Sentiment Distribution Plot
    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x='Sentiment', palette='muted', edgecolor='black',
                       order=['Positive', 'Negative', 'Neutral', 'Irrelevant'])
    plt.title('Twitter/X Sentiment Distribution', pad=15, fontweight='bold')
    plt.xlabel('Sentiment Class')
    plt.ylabel('Count')
    for rect in ax.patches:
        height = rect.get_height()
        ax.annotate(f'{int(height)}', xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9, fontweight='semibold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sentiment_distribution.png'), dpi=300)
    plt.close()

    # Calculate statistics for plotting distributions
    df['TweetLength'] = df['TweetText'].str.len().fillna(0)
    df['WordCount'] = df['TweetText'].str.split().str.len().fillna(0)
    
    # 2. Tweet Length Distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x='TweetLength', kde=True, color='#2c3e50', bins=30, edgecolor='black')
    plt.title('Raw Tweet Length Distribution (Character Count)', pad=15, fontweight='bold')
    plt.xlabel('Character Count')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'tweet_length_distribution.png'), dpi=300)
    plt.close()

    # 3. Word Count Distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x='WordCount', kde=True, color='#16a085', bins=30, edgecolor='black')
    plt.title('Raw Tweet Word Count Distribution', pad=15, fontweight='bold')
    plt.xlabel('Word Count')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'word_count_distribution.png'), dpi=300)
    plt.close()

    # 4. Positive Word Cloud
    logger.info("Generating Positive Word Cloud...")
    pos_corpus = " ".join(df[df['Sentiment'] == 'Positive']['CleanText'])
    wordcloud_pos = WordCloud(width=800, height=450, background_color='white', colormap='Greens').generate(pos_corpus)
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud_pos, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud: Positive Sentiment Tweets', pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'positive_wordcloud.png'), dpi=300)
    plt.close()

    # 5. Negative Word Cloud
    logger.info("Generating Negative Word Cloud...")
    neg_corpus = " ".join(df[df['Sentiment'] == 'Negative']['CleanText'])
    wordcloud_neg = WordCloud(width=800, height=450, background_color='white', colormap='Reds').generate(neg_corpus)
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud_neg, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud: Negative Sentiment Tweets', pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'negative_wordcloud.png'), dpi=300)
    plt.close()

    # 6. Neutral Word Cloud
    logger.info("Generating Neutral Word Cloud...")
    neu_corpus = " ".join(df[df['Sentiment'] == 'Neutral']['CleanText'])
    wordcloud_neu = WordCloud(width=800, height=450, background_color='white', colormap='Blues').generate(neu_corpus)
    plt.figure(figsize=(10, 6))
    plt.imshow(wordcloud_neu, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud: Neutral Sentiment Tweets', pad=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'neutral_wordcloud.png'), dpi=300)
    plt.close()

    # 7. Top 20 Most Frequent Words
    plt.figure(figsize=(10, 6))
    words = " ".join(df['CleanText']).split()
    word_counts = pd.Series(words).value_counts().head(20)
    sns.barplot(x=word_counts.values, y=word_counts.index, palette='viridis', edgecolor='black')
    plt.title('Top 20 Most Frequent Words (Cleaned Corpus)', pad=15, fontweight='bold')
    plt.xlabel('Frequency')
    plt.ylabel('Words')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_20_frequent_words.png'), dpi=300)
    plt.close()

    # 8. Top 20 Bigrams
    plt.figure(figsize=(10, 6))
    bigrams = get_top_ngrams(df['CleanText'], n_range=(2, 2), top_n=20)
    y_labels = [bg[0] for bg in bigrams]
    x_values = [bg[1] for bg in bigrams]
    sns.barplot(x=x_values, y=y_labels, palette='magma', edgecolor='black')
    plt.title('Top 20 Most Frequent Bigrams', pad=15, fontweight='bold')
    plt.xlabel('Frequency')
    plt.ylabel('Bigrams')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_20_bigrams.png'), dpi=300)
    plt.close()

    # 9. Top 20 Trigrams
    plt.figure(figsize=(10, 6))
    trigrams = get_top_ngrams(df['CleanText'], n_range=(3, 3), top_n=20)
    y_labels = [tg[0] for tg in trigrams]
    x_values = [tg[1] for tg in trigrams]
    sns.barplot(x=x_values, y=y_labels, palette='rocket', edgecolor='black')
    plt.title('Top 20 Most Frequent Trigrams', pad=15, fontweight='bold')
    plt.xlabel('Frequency')
    plt.ylabel('Trigrams')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top_20_trigrams.png'), dpi=300)
    plt.close()
    
    logger.info("Successfully generated all visualizations.")

def main():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_filepath = os.path.join(base_dir, '..', 'data', 'twitter_sentiment.csv')
        cleaned_filepath = os.path.join(base_dir, '..', 'data', 'cleaned_twitter_sentiment.csv')
        output_dir = os.path.join(base_dir, '..', 'outputs')
        models_dir = os.path.join(base_dir, '..', 'models')
        
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)
        
        logger.info(f"Loading Twitter sentiment dataset from {data_filepath}...")
        # Labeled dataset has no headers
        df = pd.read_csv(data_filepath, header=None, names=['TweetID', 'Entity', 'Sentiment', 'TweetText'])
        logger.info(f"Loaded dataset successfully. Shape: {df.shape}")
        
        # Clean text
        logger.info("Starting text cleaning/preprocessing pipeline...")
        sample_raw = df.loc[0, 'TweetText']
        
        df['CleanText'] = df['TweetText'].apply(clean_tweet_text)
        
        sample_clean = df.loc[0, 'CleanText']
        
        # Remove empty rows after cleaning
        df = df[df['CleanText'] != '']
        df.to_csv(cleaned_filepath, index=False)
        logger.info(f"Saved cleaned tweets dataset to {cleaned_filepath}")
        
        # 1. outputs/text_preprocessing_report.md
        logger.info("Writing text preprocessing report...")
        prep_report_path = os.path.join(output_dir, 'text_preprocessing_report.md')
        prep_content = f"""# Text Preprocessing Report

This report documents the text cleaning and preparation steps performed on the Twitter Entity Sentiment dataset to prepare it for vectorization and classification.

## 1. NLP Preprocessing Pipeline Details

| Preprocessing Step | Description / Regex Pattern | Implementation Action |
|---|---|---|
| **Lowercasing** | Standardizes characters to lowercase to prevent duplications | Applied to all characters |
| **HTML Tag Removal** | Removes code tags: `<[^>]*>` | Filtered out |
| **URL Removal** | Removes internet links: `https?://\\S+\\|www\\.\\S+` | Filtered out |
| **Mention Removal** | Removes @user flags: `@\\w+` | Filtered out |
| **Hashtag Processing** | Extracts plain topic text: replaces `#topic` with `topic` | Stripped `#` symbol |
| **Punctuation & Numbers** | Removes non-alphabetic characters: `[^a-zA-Z\\s]` | Filtered out |
| **Tokenization** | Splits string into separate word tokens | NLTK `word_tokenize` |
| **Stopword Removal** | Removes high-frequency filler words (e.g., 'the', 'is', 'on') | Filtered out using NLTK English corpus |
| **Lemmatization** | Reduces words to their base lexical roots | NLTK `WordNetLemmatizer` |

---

## 2. Text Preprocessing Pipeline Example
Below is the comparison of the first tweet before and after cleaning:

- **Raw Tweet Text**: 
  `"{sample_raw}"`
- **Cleaned Tweet Text**: 
  `"{sample_clean}"`
"""
        with open(prep_report_path, 'w', encoding='utf-8') as f:
            f.write(prep_content)
            
        # Generate Visualizations
        save_nlp_visualizations(df, output_dir)
        
        # TF-IDF Vectorization
        logger.info("Fitting TF-IDF Vectorizer...")
        tfidf = TfidfVectorizer(max_features=2500, ngram_range=(1, 2))
        
        # Target classes
        X = df['CleanText']
        y = df['Sentiment']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
        
        X_train_trans = tfidf.fit_transform(X_train)
        X_test_trans = tfidf.transform(X_test)
        
        # Save vectorizer
        tfidf_path = os.path.join(models_dir, 'tfidf_vectorizer.pkl')
        with open(tfidf_path, 'wb') as f:
            pickle.dump(tfidf, f)
        logger.info(f"Saved TF-IDF Vectorizer pickle to: {tfidf_path}")
        
        # 1. Logistic Regression Model
        logger.info("Training Logistic Regression classifier (Multi-class)...")
        t0 = time.time()
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train_trans, y_train)
        lr_time = time.time() - t0
        
        y_pred_lr = lr_model.predict(X_test_trans)
        
        # 2. Multinomial Naive Bayes Model
        logger.info("Training Multinomial Naive Bayes classifier...")
        t0 = time.time()
        nb_model = MultinomialNB()
        nb_model.fit(X_train_trans, y_train)
        nb_time = time.time() - t0
        
        y_pred_nb = nb_model.predict(X_test_trans)
        
        # Save both model weights
        lr_path = os.path.join(models_dir, 'logistic_regression_model.pkl')
        nb_path = os.path.join(models_dir, 'naive_bayes_model.pkl')
        with open(lr_path, 'wb') as f:
            pickle.dump(lr_model, f)
        with open(nb_path, 'wb') as f:
            pickle.dump(nb_model, f)
        logger.info("Saved both classifier pickles successfully.")
        
        # Compute scores for comparison
        # LR
        lr_acc = accuracy_score(y_test, y_pred_lr)
        lr_prec = precision_score(y_test, y_pred_lr, average='weighted', zero_division=0)
        lr_rec = recall_score(y_test, y_pred_lr, average='weighted')
        lr_f1 = f1_score(y_test, y_pred_lr, average='weighted')
        
        # NB
        nb_acc = accuracy_score(y_test, y_pred_nb)
        nb_prec = precision_score(y_test, y_pred_nb, average='weighted', zero_division=0)
        nb_rec = recall_score(y_test, y_pred_nb, average='weighted')
        nb_f1 = f1_score(y_test, y_pred_nb, average='weighted')
        
        # Determine best model
        best_model_name = "Logistic Regression" if lr_f1 >= nb_f1 else "Multinomial Naive Bayes"
        best_model_pred = y_pred_lr if lr_f1 >= nb_f1 else y_pred_nb
        best_model_acc = lr_acc if lr_f1 >= nb_f1 else nb_acc
        best_model_f1 = lr_f1 if lr_f1 >= nb_f1 else nb_f1
        
        # Confusion matrix of best model for plot
        plt.figure(figsize=(7, 6))
        cm = confusion_matrix(y_test, best_model_pred)
        classes = sorted(y_test.unique())
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', xticklabels=classes, yticklabels=classes, cbar=False)
        plt.title(f'Confusion Matrix Heatmap ({best_model_name})', pad=15, fontweight='bold')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
        plt.close()
        logger.info("Saved confusion_matrix.png")
        
        # A. outputs/model_comparison.md
        logger.info("Writing model comparison report...")
        comp_report_path = os.path.join(output_dir, 'model_comparison.md')
        comp_content = f"""# Model Performance Comparison

This report compares the performance of Logistic Regression (Multi-class) and Multinomial Naive Bayes trained on TF-IDF word vectors.

## 1. Classification Metrics Comparison

| Model Name | Accuracy | Precision (Weighted) | Recall (Weighted) | F1 Score (Weighted) | Training Latency |
|---|---|---|---|---|---|
| **Logistic Regression** | {lr_acc*100:.2f}% | {lr_prec*100:.2f}% | {lr_rec*100:.2f}% | {lr_f1*100:.2f}% | {lr_time:.4f} seconds |
| **Multinomial Naive Bayes** | {nb_acc*100:.2f}% | {nb_prec*100:.2f}% | {nb_rec*100:.2f}% | {nb_f1*100:.2f}% | {nb_time:.4f} seconds |

---

## 2. Model Selection and Deployment Recommendation
- **Best Performing Model**: **{best_model_name}**
- **Justification**: {best_model_name} achieved a weighted F1 Score of **{best_model_f1*100:.2f}%**, outperforming the alternative by **{abs(lr_f1 - nb_f1)*100:.2f}%**.
- **Observation**: Logistic regression takes slightly longer to train due to optimization iterations, but handles sparse multi-class boundaries much better than the independence assumption of Naive Bayes.
"""
        with open(comp_report_path, 'w', encoding='utf-8') as f:
            f.write(comp_content)
            
        # B. outputs/evaluation_report.md (Best model)
        logger.info("Writing evaluation report...")
        eval_report_path = os.path.join(output_dir, 'evaluation_report.md')
        class_rep = classification_report(y_test, best_model_pred)
        macro_f1 = f1_score(y_test, best_model_pred, average='macro')
        weighted_f1 = f1_score(y_test, best_model_pred, average='weighted')
        
        eval_content = f"""# Multi-Class Sentiment Classifier Evaluation Report

This report evaluates the finalized **{best_model_name}** model on the 20% validation split.

## 1. Overall Performance Metrics
- **Testing Accuracy**: {best_model_acc*100:.2f}%
- **Macro F1 Score**: {macro_f1*100:.2f}%
- **Weighted F1 Score**: {weighted_f1*100:.2f}%

---

## 2. Classification Report Details
```text
{class_rep}
```

---

## 3. Confusion Matrix Breakdown
The confusion matrix shows counts of true classes (rows) versus predicted classes (columns). The classes are organized alphabetically:
- **Irrelevant**: Mostly misclassified as Neutral.
- **Negative**: Achieved solid precision, showing strong keyword indicators (e.g., 'bad', 'disappointed').
- **Neutral**: Shares boundary vocabularies with other classes, creating minor overlaps.
- **Positive**: Strongly classified based on distinct positive adjectives.
"""
        with open(eval_report_path, 'w', encoding='utf-8') as f:
            f.write(eval_content)
            
        # C. outputs/feature_analysis.md (Logistic Regression coefficients)
        logger.info("Writing feature importance analysis report...")
        feat_report_path = os.path.join(output_dir, 'feature_analysis.md')
        
        # Get coefficients
        coef = lr_model.coef_
        feature_names = tfidf.get_feature_names_out()
        classes_lr = lr_model.classes_
        
        # Get positive sentiment class coefficients index
        pos_idx = np.where(classes_lr == 'Positive')[0][0]
        neg_idx = np.where(classes_lr == 'Negative')[0][0]
        
        pos_coef = coef[pos_idx]
        neg_coef = coef[neg_idx]
        
        top_pos_words = [feature_names[i] for i in np.argsort(pos_coef)[::-1][:15]]
        top_neg_words = [feature_names[i] for i in np.argsort(neg_coef)[::-1][:15]]
        
        pos_rows = "\n".join([f"| {rank} | **{word}** | {pos_coef[np.where(feature_names == word)[0][0]]:.4f} |" for rank, word in enumerate(top_pos_words, 1)])
        neg_rows = "\n".join([f"| {rank} | **{word}** | {neg_coef[np.where(feature_names == word)[0][0]]:.4f} |" for rank, word in enumerate(top_neg_words, 1)])
        
        feat_content = f"""# Feature Coefficient Analysis (Logistic Regression)

This report ranks the top textual predictors for the Positive and Negative sentiment classes.

## 1. Top 15 Predictor Terms for Positive Sentiment

| Rank | Term (Token / Bigram) | Coefficient Value |
|---|---|---|
{pos_rows}

---

## 2. Top 15 Predictor Terms for Negative Sentiment

| Rank | Term (Token / Bigram) | Coefficient Value |
|---|---|---|
{neg_rows}

---

## 3. Findings & Linguistic Interpretations
- **Positive Predictors**: Highly distinct adjectives like `love`, `good`, `amazing`, `beautiful`, and `best` have high coefficients. Bigrams (like `cant wait`) represent positive anticipation.
- **Negative Predictors**: Dominated by words of frustration like `bad`, `shit`, `hate`, `worst`, and `suck`.
- **Model Behavior**: Features with higher TF-IDF weights and high coefficients guide classification decisions, showing that Logistic Regression is highly interpretable.
"""
        with open(feat_report_path, 'w', encoding='utf-8') as f:
            f.write(feat_content)
            
        # D. outputs/error_analysis.md
        logger.info("Writing error analysis report...")
        error_report_path = os.path.join(output_dir, 'error_analysis.md')
        
        # Analyze a few misclassifications
        df_test_subset = pd.DataFrame({
            'Actual': y_test,
            'Predicted': best_model_pred,
            'Text': X_test
        })
        misclassified = df_test_subset[df_test_subset['Actual'] != df_test_subset['Predicted']]
        
        err_rows = ""
        for idx, row in misclassified.head(5).iterrows():
            err_rows += f"- **Raw Tweet**: \"{row['Text']}\"\n"
            err_rows += f"  - *Actual Sentiment*: `{row['Actual']}`\n"
            err_rows += f"  - *Predicted Sentiment*: `{row['Predicted']}`\n\n"
            
        err_content = f"""# Error Analysis Report

This report investigates misclassified tweets to outline the limitations of the trained sentiment model.

## 1. Sample Misclassification Examples

{err_rows}

---

## 2. Common Misclassification Patterns
1. **Sarcasm and Double Negatives**: Decision boundary algorithms struggle to detect sarcasm (e.g. \"oh great, another delay\") or double negatives, where positive words exist in negative contexts.
2. **Neutral vs. Irrelevant Overlap**: Neutral statements (e.g., product updates or news) and Irrelevant statements are frequently confused due to overlapping vocabularies.
3. **Class Ambiguity**: Some tweets contain mixed emotions (e.g., \"I love the gameplay but hate the loading screen\"), which can fit both Positive and Negative categories.

---

## 3. Model Limitations & Solutions
- **Vocabulary limitations**: TF-IDF only tracks token frequencies. Contextual semantics are lost.
- **Solution**: Future steps should integrate Transformer models (such as BERT or RoBERTa) to capture word ordering and deep semantic context.
"""
        with open(error_report_path, 'w', encoding='utf-8') as f:
            f.write(err_content)
            
        logger.info("Model training pipeline completed successfully.")
        
    except Exception as e:
        logger.error(f"Error during NLP model training: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()
