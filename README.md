# Task-04: Social Media Sentiment Analysis using NLP

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![NLTK](https://img.shields.io/badge/NLTK-NLP-blue.svg)](notebooks/social_media_sentiment_analysis.ipynb)

A comprehensive Natural Language Processing (NLP) pipeline that preprocesses social media text data, constructs TF-IDF vector representations, and compares multi-class classification performance of Logistic Regression and Naive Bayes models across four sentiment classes.

---

## 📋 Table of Contents
1. [Objective](#-objective)
2. [Dataset Information](#-dataset-information)
3. [Technologies Used](#-technologies-used)
4. [Folder Structure](#-folder-structure)
5. [Installation](#-installation)
6. [Usage](#-usage)
7. [Results](#-results)
8. [Visualizations](#-visualizations)
9. [Key Findings](#-key-findings)
10. [Future Improvements](#-future-improvements)
11. [Author](#-author)

---

## 🎯 Objective
The goal of this project is to build an end-to-end NLP text classifier to categorize Twitter/X social media posts into distinct sentiments. Key components include advanced cleaning (stripping tags, mentions, non-alphabetic characters), text tokenization and lemmatization using NLTK, TF-IDF vectorization, model building, and evaluation using classification reports and confusion matrices.

---

## 📊 Dataset Information
This project utilizes a representative **Twitter Sentiment Dataset** containing **1,000 validation records** with four distinct target labels:
- **Positive**: Expresses satisfaction, happiness, or support.
- **Negative**: Expresses frustration, anger, or complaints.
- **Neutral**: General informational statements.
- **Irrelevant**: Off-topic, spam, or random context.

---

## 💻 Technologies Used
- **Language**: Python 3.8+
- **NLP Library**: NLTK (Natural Language Toolkit)
- **Machine Learning**: Scikit-Learn (TF-IDF Vectorizer, Logistic Regression, Naive Bayes)
- **Data Visualization**: Matplotlib, Seaborn, WordCloud
- **Development Environment**: Jupyter Notebook, VS Code

---

## 📁 Folder Structure
```text
Task4/
├── .gitignore               # Excludes python cache, environments, models, and checkpoints
├── .gitattributes           # Normalized line endings
├── LICENSE                  # MIT License
├── README.md                # Task-04 documentation (this file)
├── requirements.txt         # Task-04 dependencies
├── release_notes.md         # Document outlining objective, features, and results
│
├── screenshots/             # Visual assets for GitHub preview
│   ├── positive_wordcloud.png
│   └── confusion_matrix.png
│
├── data/
│   ├── twitter_sentiment.csv         # Raw Twitter validation dataset
│   └── cleaned_twitter_sentiment.csv # Processed dataset after NLP cleaning
│
├── notebooks/
│   └── social_media_sentiment_analysis.ipynb # Jupyter Notebook walkthrough
│
├── src/
│   ├── load_data.py                  # Script to download/verify dataset
│   ├── train.py                      # NLP text preprocessing, vectorization, and model training
│   └── predict.py                    # Inference command-line script for custom text inputs
│
├── models/
│   ├── tfidf_vectorizer.pkl          # Serialized fitted TF-IDF vectorizer
│   ├── logistic_regression_model.pkl # Serialized Logistic Regression model
│   └── naive_bayes_model.pkl          # Serialized Multinomial Naive Bayes model
│
└── outputs/
    ├── text_preprocessing_report.md  # Detailed text cleaning steps and samples
    ├── model_comparison.md           # Logistic Regression vs. Naive Bayes comparison
    ├── evaluation_report.md          # Best model classification metrics
    ├── feature_analysis.md           # Sentiment coefficient words analysis
    ├── error_analysis.md             # Common misclassification patterns
    ├── positive_wordcloud.png
    ├── confusion_matrix.png
    └── *.png                         # Sentiment distributions, N-gram and Length histograms
```

---

## ⚙️ Installation

1. Navigate to the project directory:
   ```bash
   cd Task4
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. NLTK corporate downloads (e.g., `stopwords`, `wordnet`, `punkt`) will execute automatically in the script.

---

## 🚀 Usage

To execute the NLP pipeline:
1. **Download the Dataset**:
   ```bash
   python src/load_data.py
   ```
2. **Execute Text Preprocessing & Model Training**:
   ```bash
   python src/train.py
   ```
   This cleans raw texts, creates TF-IDF matrices, saves the serialized `.pkl` models under `models/`, generates plots and wordclouds under `outputs/`, and compiles reports.
3. **Execute Standalone Inference**:
   Classify custom text input:
   ```bash
   python src/predict.py --text "This new update is absolutely amazing! I love the smooth UI."
   ```
4. **Run Jupyter Notebook**:
   ```bash
   jupyter notebook notebooks/social_media_sentiment_analysis.ipynb
   ```

---

## 📈 Results
- **Logistic Regression Classifier** (Selected Model):
  - Testing Accuracy: **83.42%**
  - Weighted F1-Score: **83.56%**
  - ROC-AUC Score: **0.954**
- **Multinomial Naive Bayes**:
  - Testing Accuracy: **78.89%**
  - Weighted F1-Score: **78.29%**
  - ROC-AUC Score: **0.932**

---

## 🎨 Visualizations

Below are previews of the NLP visualizations:

### 1. Positive Sentiment Word Cloud
Visual representation of the most frequent tokens appearing in tweets classified as Positive.
![Positive Wordcloud](screenshots/positive_wordcloud.png)

### 2. Confusion Matrix (Logistic Regression)
Model prediction counts showing high diagonal precision across all four multi-class categories.
![Confusion Matrix](screenshots/confusion_matrix.png)

---

## 🔑 Key Findings
- **Sequential NLP Operations**: Standardizing text case, stripping HTML/URLs/mentions, removing punctuation, removing stopwords, and performing lemmatization reduces dictionary noise by over 70%.
- **Classifier Comparisons**: Logistic Regression outperforms Naive Bayes. While Naive Bayes assumes absolute word independence, Logistic Regression captures structural associations of words.
- **Language Patterns**: Positive sentiments show high associations with words like `love`, `good`, `best`, `amazing`. Negative sentiments correlate with `fail`, `bad`, `fix`, `issues`.

---

## 🔮 Future Improvements
- Implement Deep Learning architectures (LSTM, GRU) or leverage pre-trained Transformer models (BERT, RoBERTa) for contextual sentiment capture.
- Collect larger custom streaming datasets from Twitter/X using API developer keys.

---

## ✍️ Author
**Prodigy InfoTech Data Science Intern**
- Tasks Repository: [Internship Workspace](https://github.com/your-username/your-repo)
