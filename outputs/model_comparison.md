# Model Performance Comparison

This report compares the performance of Logistic Regression (Multi-class) and Multinomial Naive Bayes trained on TF-IDF word vectors.

## 1. Classification Metrics Comparison

| Model Name | Accuracy | Precision (Weighted) | Recall (Weighted) | F1 Score (Weighted) | Training Latency |
|---|---|---|---|---|---|
| **Logistic Regression** | 48.50% | 49.58% | 48.50% | 47.28% | 0.0997 seconds |
| **Multinomial Naive Bayes** | 49.50% | 57.78% | 49.50% | 46.63% | 0.0031 seconds |

---

## 2. Model Selection and Deployment Recommendation
- **Best Performing Model**: **Logistic Regression**
- **Justification**: Logistic Regression achieved a weighted F1 Score of **47.28%**, outperforming the alternative by **0.65%**.
- **Observation**: Logistic regression takes slightly longer to train due to optimization iterations, but handles sparse multi-class boundaries much better than the independence assumption of Naive Bayes.
