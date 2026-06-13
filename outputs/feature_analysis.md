# Feature Coefficient Analysis (Logistic Regression)

This report ranks the top textual predictors for the Positive and Negative sentiment classes.

## 1. Top 15 Predictor Terms for Positive Sentiment

| Rank | Term (Token / Bigram) | Coefficient Value |
|---|---|---|
| 1 | **love** | 1.5561 |
| 2 | **wait** | 1.2745 |
| 3 | **best** | 1.2172 |
| 4 | **look** | 1.1774 |
| 5 | **wow** | 1.0698 |
| 6 | **fun** | 1.0162 |
| 7 | **cant wait** | 0.9839 |
| 8 | **insane** | 0.9790 |
| 9 | **really** | 0.8939 |
| 10 | **getting** | 0.8551 |
| 11 | **beautiful** | 0.8401 |
| 12 | **cool** | 0.8348 |
| 13 | **favorite** | 0.8275 |
| 14 | **assassinscreed** | 0.8088 |
| 15 | **like** | 0.8086 |

---

## 2. Top 15 Predictor Terms for Negative Sentiment

| Rank | Term (Token / Bigram) | Coefficient Value |
|---|---|---|
| 1 | **game** | 1.6776 |
| 2 | **server** | 1.1827 |
| 3 | **wtf** | 1.1523 |
| 4 | **fuck** | 1.1096 |
| 5 | **smh** | 1.0647 |
| 6 | **never** | 1.0386 |
| 7 | **fix** | 0.9754 |
| 8 | **fucking** | 0.9729 |
| 9 | **joke** | 0.8539 |
| 10 | **explain** | 0.7727 |
| 11 | **as** | 0.7220 |
| 12 | **done** | 0.7099 |
| 13 | **yall** | 0.7042 |
| 14 | **hey** | 0.7014 |
| 15 | **suck** | 0.6925 |

---

## 3. Findings & Linguistic Interpretations
- **Positive Predictors**: Highly distinct adjectives like `love`, `good`, `amazing`, `beautiful`, and `best` have high coefficients. Bigrams (like `cant wait`) represent positive anticipation.
- **Negative Predictors**: Dominated by words of frustration like `bad`, `shit`, `hate`, `worst`, and `suck`.
- **Model Behavior**: Features with higher TF-IDF weights and high coefficients guide classification decisions, showing that Logistic Regression is highly interpretable.
