# Text Preprocessing Report

This report documents the text cleaning and preparation steps performed on the Twitter Entity Sentiment dataset to prepare it for vectorization and classification.

## 1. NLP Preprocessing Pipeline Details

| Preprocessing Step | Description / Regex Pattern | Implementation Action |
|---|---|---|
| **Lowercasing** | Standardizes characters to lowercase to prevent duplications | Applied to all characters |
| **HTML Tag Removal** | Removes code tags: `<[^>]*>` | Filtered out |
| **URL Removal** | Removes internet links: `https?://\S+\|www\.\S+` | Filtered out |
| **Mention Removal** | Removes @user flags: `@\w+` | Filtered out |
| **Hashtag Processing** | Extracts plain topic text: replaces `#topic` with `topic` | Stripped `#` symbol |
| **Punctuation & Numbers** | Removes non-alphabetic characters: `[^a-zA-Z\s]` | Filtered out |
| **Tokenization** | Splits string into separate word tokens | NLTK `word_tokenize` |
| **Stopword Removal** | Removes high-frequency filler words (e.g., 'the', 'is', 'on') | Filtered out using NLTK English corpus |
| **Lemmatization** | Reduces words to their base lexical roots | NLTK `WordNetLemmatizer` |

---

## 2. Text Preprocessing Pipeline Example
Below is the comparison of the first tweet before and after cleaning:

- **Raw Tweet Text**: 
  `"I mentioned on Facebook that I was struggling for motivation to go for a run the other day, which has been translated by Tom’s great auntie as ‘Hayley can’t get out of bed’ and told to his grandma, who now thinks I’m a lazy, terrible person 🤣"`
- **Cleaned Tweet Text**: 
  `"mentioned facebook struggling motivation go run day translated tom great auntie hayley cant get bed told grandma think im lazy terrible person"`
