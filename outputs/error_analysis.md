# Error Analysis Report

This report investigates misclassified tweets to outline the limitations of the trained sentiment model.

## 1. Sample Misclassification Examples

- **Raw Tweet**: "bruuuhhh wtf wrong gay as pc player"
  - *Actual Sentiment*: `Irrelevant`
  - *Predicted Sentiment*: `Negative`

- **Raw Tweet**: "gun love tentacle reason excited keepplaying newest dlc bitlyvmyme"
  - *Actual Sentiment*: `Neutral`
  - *Predicted Sentiment*: `Positive`

- **Raw Tweet**: "wan na shit"
  - *Actual Sentiment*: `Positive`
  - *Predicted Sentiment*: `Neutral`

- **Raw Tweet**: "today fun ive watching interacting overwatch league long time"
  - *Actual Sentiment*: `Irrelevant`
  - *Predicted Sentiment*: `Positive`

- **Raw Tweet**: "yo lowkey feel like amazon always charging random amount shit didnt buy"
  - *Actual Sentiment*: `Negative`
  - *Predicted Sentiment*: `Neutral`



---

## 2. Common Misclassification Patterns
1. **Sarcasm and Double Negatives**: Decision boundary algorithms struggle to detect sarcasm (e.g. "oh great, another delay") or double negatives, where positive words exist in negative contexts.
2. **Neutral vs. Irrelevant Overlap**: Neutral statements (e.g., product updates or news) and Irrelevant statements are frequently confused due to overlapping vocabularies.
3. **Class Ambiguity**: Some tweets contain mixed emotions (e.g., "I love the gameplay but hate the loading screen"), which can fit both Positive and Negative categories.

---

## 3. Model Limitations & Solutions
- **Vocabulary limitations**: TF-IDF only tracks token frequencies. Contextual semantics are lost.
- **Solution**: Future steps should integrate Transformer models (such as BERT or RoBERTa) to capture word ordering and deep semantic context.
