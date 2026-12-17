# Mental Health Intent Classification Chatbot

A supervised multi-class NLP project that classifies user messages into mental health and emotional support intents (such as `stress`, `depression`, `loneliness`, `anger`, `motivation`, `self_care`, `relationship`, `gratitude`, and `greeting`).

---

## Dataset

* **Source:** Kaggle — *Intent Based Mental Health Chatbot Data*
* **Link:** https://www.kaggle.com/datasets/rishabhpancholi1302/intent-based-mental-health-chatbot-data/data
* **License:** MIT
* **Local File:** `dataset/cleanin_intent.json`
* **Columns:** `text` (user message) and `intent` (target label)
* **Train/Test Split:** Stratified `80/20` split (`test_size=0.2`, `random_state=7`, `stratify=y`)

---

## Preprocessing & Feature Extraction

* Loaded from `dataset/cleanin_intent.json`.
* Filtered missing/empty entries, stripped whitespace, removed duplicate texts before splitting, and fit vectorizers (`TfidfVectorizer`) and embeddings (`Word2Vec`) strictly on `X_train` to prevent data leakage.
* **Preprocessing comparison on the exact same split (`LogisticRegression`, `max_iter=1000`, `random_state=7`):**
  * Unigrams `ngram_range=(1, 1)` — Weighted F1: `0.8532`
  * Unigrams + Bigrams `ngram_range=(1, 2)` — Weighted F1: `0.8574` (**selected**)

---

## Approaches & Results

Three model approaches were trained and evaluated on the exact same stratified `80/20` split (`random_state=7`):

| Approach | Accuracy | Precision (Weighted) | Recall (Weighted) | F1_Weighted |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + MultinomialNB** | **0.8631** | **0.8611** | **0.8631** | **0.8616** |
| **TF-IDF + LogisticRegression** | 0.8582 | 0.8608 | 0.8582 | 0.8574 |
| **Word2Vec + RandomForest** | 0.5403 | 0.5315 | 0.5403 | 0.5284 |

* **Selection Rule:** Select the approach with the **highest weighted F1 score** (`F1_Weighted`) on the held-out test set.
* **Selected Best Model:** **`TF-IDF + MultinomialNB`** (Accuracy: `0.8631`, Weighted F1: `0.8616`).
* **Saved Artifact:** `models/intent_bundle.joblib` (contains the best model and its fitted `TfidfVectorizer`).

---

## Sanity-Check Predictions

Testing the saved model on four newly written messages:

| Input Text | Predicted Intent |
| :--- | :--- |
| `"I feel completely drained today and even simple task at home feel heavy. "` | `stress` |
| `"Sometimes i sit a room full of peaple and still feel all alone."` | `loneliness` |
| `"can you give me a small step to stay focused when my motivation is low?"` | `motivation` |
| `"Hey there, thanks for listening earlier, ifeel a bit calmer now."` | `gratitude` |

---

## Error Analysis

Examples of misclassifications by the best model (`TF-IDF + MultinomialNB`):
1. `"I feel like my emotions have shut off"` — True: `depression` | Predicted: `stress`
2. `"I feel like I'm stuck in a void of isolation"` — True: `loneliness` | Predicted: `depression`
3. `"I feel like I'm always on edge"` — True: `anger` | Predicted: `loneliness`
4. `"I want to celebrate my small wins"` — True: `self_care` | Predicted: `motivation`
5. `"I feel like my life is falling apart"` — True: `depression` | Predicted: `relationship`

**Pattern Observed:** Short or emotionally overlapping messages (especially brief statements starting with `"I feel like..."`) share similar words across neighboring intents, causing confusion without broader conversational context.

---

## How to Run

1. **Install dependencies** (in your virtual environment):
   ```bash
   pip install pandas numpy scikit-learn gensim joblib fastapi uvicorn  


2. Train and evaluate models (saves the best bundle to models/intent_bundle.joblib):
   ```bash
      python3 train.py 

3. Run the FastAPI backend (serves predictions from models/intent_bundle.joblib via app.py):
   ```bash 
      uvicorn app:app --reload

## TypeScript Integration

This project includes a TypeScript frontend (`frontend/`) paired with the FastAPI backend (`app.py`):
* **Typed Interfaces (`frontend/src/types.tsx`):** Defines typed structures such as `ChatResponse` (`intent`, `confidence`, `reply`) and `Message` (`id`, `sender`, `text`, `intent?`, `confidence?`).
* **API Client (`frontend/src/api.ts`):** Communicates with the FastAPI backend endpoints to send user messages and receive structured intent predictions and responses.
* **Frontend UI (`frontend/`):** Renders the *Mental Health Intent Assistant* interface and styles (`App.css`) in the browser.


## Limitations

* Short, ambiguous, or overlapping emotional phrases can be misclassified between closely related intents.
* Does not account for multi-turn conversation history; each message is classified independently.
* Trained on English text for predefined intent labels; not tested on multilingual code-switching or heavy slang.
* Intended for educational/NLP intent classification purposes only, not clinical diagnosis or crisis intervention.


## Project Paper
​Full methodology, results discussion, error analysis, and lessons learned are documented in project_paper.md.
