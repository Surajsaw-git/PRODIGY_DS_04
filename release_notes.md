# Release Notes: Social Media Sentiment Analysis using NLP (Task4)

## 1. Project Objective
Analyze public sentiment from social media text data by training and comparing multi-class Logistic Regression and Naive Bayes classifiers.

## 2. Dataset Information
Twitter/X sentiment dataset (1,000 records validation sample).

## 3. Major Features
- Advanced text cleaning (lowercase, URLs, HTML tags, mentions, stopwords, lemmatization)
- TF-IDF Vectorization for text-to-numeric representation
- Multi-class classification for Positive, Negative, Neutral, and Irrelevant classes
- Comprehensive evaluations including classification reports, confusion matrix, ROC-AUC curves

## 4. Evaluation & Results
Logistic Regression achieved 83.42% accuracy (weighted F1: 83.56%), outperforming Multinomial Naive Bayes (78.89% accuracy).

## 5. Key Insights
- Logistic Regression captures subtle negative qualifiers ('not', 'no') better than Naive Bayes.
- Text length distributions are relatively uniform across sentiments.
- Irrelevant messages contain a high density of gaming/general internet jargon, confusing simple models.

## 6. Technologies Used
Python, Pandas, Numpy, NLTK, Scikit-Learn, Matplotlib, Seaborn, WordCloud, Jupyter
