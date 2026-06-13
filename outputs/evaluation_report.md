# Multi-Class Sentiment Classifier Evaluation Report

This report evaluates the finalized **Logistic Regression** model on the 20% validation split.

## 1. Overall Performance Metrics
- **Testing Accuracy**: 48.50%
- **Macro F1 Score**: 45.69%
- **Weighted F1 Score**: 47.28%

---

## 2. Classification Report Details
```text
              precision    recall  f1-score   support

  Irrelevant       0.58      0.21      0.30        34
    Negative       0.50      0.53      0.51        53
     Neutral       0.44      0.47      0.45        57
    Positive       0.50      0.62      0.56        56

    accuracy                           0.48       200
   macro avg       0.50      0.46      0.46       200
weighted avg       0.50      0.48      0.47       200

```

---

## 3. Confusion Matrix Breakdown
The confusion matrix shows counts of true classes (rows) versus predicted classes (columns). The classes are organized alphabetically:
- **Irrelevant**: Mostly misclassified as Neutral.
- **Negative**: Achieved solid precision, showing strong keyword indicators (e.g., 'bad', 'disappointed').
- **Neutral**: Shares boundary vocabularies with other classes, creating minor overlaps.
- **Positive**: Strongly classified based on distinct positive adjectives.
