# Natural Language Processing (NLP) Core Concepts & Interview Guide

This guide covers the fundamental concepts of text processing and machine learning for NLP, written in a clear, interviewer-friendly format.

---

## 1. Text Preprocessing Foundations

### A. Tokenization
- **What is it?**: The process of breaking a continuous stream of text (like a tweet or paragraph) into smaller, meaningful units called **tokens** (usually individual words or subwords).
- **Why do we need it?**: Machines do not understand sentences as single units; tokenization creates the discrete building blocks for all downstream NLP tasks.
- **Example**: `"I love machine learning!"` $\rightarrow$ `["I", "love", "machine", "learning", "!"]`

### B. Stopwords Removal
- **What are stopwords?**: Common, high-frequency words in a language (like `"the"`, `"is"`, `"in"`, `"at"`, `"and"`) that carry little to no semantic meaning or sentiment.
- **Why remove them?**: Removing stopwords reduces noise and the vocabulary dimensions of the text representations, letting the model focus on high-information keywords (like nouns, adjectives, and verbs).

### C. Lemmatization vs. Stemming
- **Stemming**: A crude, rule-based approach that chops off prefixes or suffixes of words. It often yields non-dictionary roots (e.g., `"running"`, `"runs"`, `"ran"` $\rightarrow$ `"run"`, but `"studying"` $\rightarrow$ `"studi"`).
- **Lemmatization**: A dictionary-based approach that uses a morphological vocabulary database (like WordNet) to resolve a word to its grammatically correct base form, called a **lemma** (e.g., `"better"` $\rightarrow$ `"good"`, `"studying"` $\rightarrow$ `"study"`).
- **Interview Key**: Stemming is faster but less accurate; Lemmatization is slower but preserves semantic accuracy by using grammatical context.

---

## 2. Text Representation / Vectorization

### A. Bag of Words (BoW)
- **What is it?**: A text representation model that counts the occurrence of words within a document. It represents text as a sparse matrix of word frequencies, completely ignoring word order and grammar.
- **Limitation**: It prioritizes high-frequency words regardless of their relevance, which can skew classifications if not properly normalized.

### B. TF-IDF (Term Frequency-Inverse Document Frequency)
- **What is it?**: A numerical statistic that measures how important a word is to a document relative to a collection of documents (corpus).
- **Formula**:
  $$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$
  - **Term Frequency (TF)**: How often word $t$ appears in document $d$ (local weight).
  - **Inverse Document Frequency (IDF)**: $\log\left(\frac{N}{1 + n_t}\right)$, measures how rare the word is across all $N$ documents in the corpus (global weight).
- **Benefit**: It penalizes common words (like `"said"` or `"user"`) and boosts rare, highly informative keywords (like `"exceptional"` or `"fraud"`), providing a more balanced representation than a simple Bag of Words count.

---

## 3. Classification Algorithms

### A. Logistic Regression
- **How it works**: A linear classification model that applies the **sigmoid** (or softmax for multi-class) function to a linear combination of input features to output a probability score between $0$ and $1$.
- **Formula (Sigmoid)**:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
- **Linguistic Role**: Fits coefficients to each TF-IDF word feature, enabling clear feature coefficient interpretations.

### B. Multinomial Naive Bayes
- **How it works**: A probabilistic classifier based on **Bayes' Theorem** with the "naive" assumption of conditional independence between features given the class label.
- **Formula**:
  $$P(y \mid X) = \frac{P(y) \prod_{i=1}^{n} P(x_i \mid y)}{P(X)}$$
- **Linguistic Role**: Learns word likelihood probabilities for each class. It is highly effective for text classification (like spam detection) because it handles sparse data efficiently and is extremely fast to train.

---

## 4. Multi-Class Classification Strategies

To classify text into more than two classes (e.g., Positive, Negative, Neutral, Irrelevant):

### A. One-vs-Rest (OvR) / One-vs-All
- Trains $K$ separate binary classifiers (one for each class vs. all other classes combined).
- The class with the highest probability output is selected as the prediction.

### B. Multinomial Loss (Softmax)
- Used directly by Logistic Regression, fitting a single model with a **softmax** function that outputs a joint probability distribution over all $K$ classes:
  $$P(y=c \mid x) = \frac{e^{\mathbf{w}_c^T x}}{\sum_{j=1}^{K} e^{\mathbf{w}_j^T x}}$$
- This offers a theoretically sound multi-class classification and is preferred for linear boundary estimation.
