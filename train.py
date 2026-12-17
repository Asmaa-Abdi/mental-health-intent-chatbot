import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from gensim.models import Word2Vec
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, confusion_matrix
import joblib
import numpy as np
import os


df = pd.read_json("dataset/cleanin_intent.json")

X = df["text"]
y = df["intent"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=7,
    stratify=y
)
print(df.columns)

# Preprocessing comparison on the same split: unigrams (1,1) vs unigrams + bigrams (1,2)
vec_1_1 = TfidfVectorizer(ngram_range=(1, 1))
X_tr_1_1 = vec_1_1.fit_transform(X_train)
X_te_1_1 = vec_1_1.transform(X_test)
clf_1_1 = LogisticRegression(max_iter=1000, random_state=7).fit(X_tr_1_1, y_train)
f1_1_1 = f1_score(y_test, clf_1_1.predict(X_te_1_1), average="weighted", zero_division=0)

vec_1_2 = TfidfVectorizer(ngram_range=(1, 2))
X_tr_1_2 = vec_1_2.fit_transform(X_train)
X_te_1_2 = vec_1_2.transform(X_test)
clf_1_2 = LogisticRegression(max_iter=1000, random_state=7).fit(X_tr_1_2, y_train)
f1_1_2 = f1_score(y_test, clf_1_2.predict(X_te_1_2), average="weighted", zero_division=0)

print("\n--- PREPROCESSING COMPARISON (ngram_range on same split) ---")
print(f"Unigrams (1, 1) Weighted F1: {f1_1_1:.4f}")
print(f"Unigrams + Bigrams (1, 2) Weighted F1: {f1_1_2:.4f}")
best_ngram = (1, 2) if f1_1_2 >= f1_1_1 else (1, 1)
print(f"Chosen ngram_range: {best_ngram}")

# tdtf and logistic regression
vectorizer = TfidfVectorizer(ngram_range=best_ngram)
X_train_tdif = vectorizer.fit_transform(X_train)
X_test_tdif = vectorizer.transform(X_test)
lr_model = LogisticRegression(max_iter=1000, random_state=7)
lr_model.fit(X_train_tdif, y_train)
y_predict = lr_model.predict(X_test_tdif)

print("\n tdtf + logistic regression")
print("accourancy score:", accuracy_score(y_test, y_predict))
print("recall score: ", recall_score(y_test, y_predict, average="weighted"))
print("f1 score: ", f1_score(y_test, y_predict, average="weighted"))
print("percision score: ", precision_score(y_test, y_predict, average="weighted"))
print("confution matrix", confusion_matrix(y_test, y_predict))


# MultinomialNB and Tfidf
nb_model = MultinomialNB()
nb_model.fit(X_train_tdif, y_train)
y_pred = nb_model.predict(X_test_tdif)
print("\n multinominal + tdtf")
print("accourancy score:", accuracy_score(y_test, y_pred))
print("recall score: ", recall_score(y_test, y_pred, average="weighted"))
print("f1 score: ", f1_score(y_test, y_pred, average="weighted"))
print("percision score: ", precision_score(y_test, y_pred, average="weighted"))
print("confution matrix", confusion_matrix(y_test, y_pred))


# Word2Vec + random forast
train_tokens = [text.lower().split() for text in X_train]
w2v = Word2Vec(sentences=train_tokens, vector_size=100, window=5, min_count=1, workers=4, seed=42)
test = [text.lower().split() for text in X_test]


def doc_to_vec(tokens):
    valid_words = [w for w in tokens if w in w2v.wv.key_to_index]
    if len(valid_words) > 0:
        return np.mean([w2v.wv[word] for word in valid_words], axis=0)
    else:
        return np.zeros(100)


X_train_w2v = np.array([doc_to_vec(tokens) for tokens in train_tokens])
x_test_w2v = np.array([doc_to_vec(tokens) for tokens in test])

rf_model = RandomForestClassifier(random_state=7)
rf_model.fit(X_train_w2v, y_train)
y_pred_rf = rf_model.predict(x_test_w2v)
print("\n word2vector + random forest")

print("accourancy score:", accuracy_score(y_test, y_pred_rf))
print("recall score: ", recall_score(y_test, y_pred_rf, average="weighted"))
print("f1 score: ", f1_score(y_test, y_pred_rf, average="weighted"))
print("percision score: ", precision_score(y_test, y_pred_rf, average="weighted"))
print("confution matrix", confusion_matrix(y_test, y_pred_rf))


# Comparison table & best model selection (rule: highest weighted F1)
labels = sorted(y_test.unique())
candidates = [
    ("TF-IDF + LogisticRegression", lr_model, y_predict, "tfidf"),
    ("TF-IDF + MultinomialNB", nb_model, y_pred, "tfidf"),
    ("Word2Vec + RandomForest", rf_model, y_pred_rf, "w2v"),
]

table_rows = []
for name, _, preds, _ in candidates:
    table_rows.append({
        "Approach": name,
        "Accuracy": round(accuracy_score(y_test, preds), 4),
        "Precision": round(precision_score(y_test, preds, average="weighted", zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds, average="weighted", zero_division=0), 4),
        "F1_Weighted": round(f1_score(y_test, preds, average="weighted", zero_division=0), 4),
    })

comp_df = pd.DataFrame(table_rows).sort_values(by="F1_Weighted", ascending=False).reset_index(drop=True)
print("\n--- COMPARISON TABLE ---")
print(comp_df.to_string(index=False))

for name, _, preds, _ in candidates:
    per_class = dict(zip(labels, [round(x, 4) for x in f1_score(y_test, preds, labels=labels, average=None, zero_division=0)]))
    print(f"Per-class F1 ({name}): {per_class}")

best_name, best_model, best_preds, best_repr = max(
    candidates,
    key=lambda item: f1_score(y_test, item[2], average="weighted", zero_division=0),
)
print(f"\nBest model selected (highest weighted F1): {best_name}")


sanity_chack = [
    "I feel completely drained today and even simple task at home feel heavy. ",
    "Sometimes i sit a room full of peaple and still feel all alone.",
    "can you give me a small step to stay focused when my motivation is low?",
    "Hey there, thanks for listening earlier, ifeel a bit calmer now.",
]


if best_repr == "tfidf":
    x_sanity = vectorizer.transform(sanity_chack)
else:
    x_sanity = np.array([doc_to_vec(t.lower().split()) for t in sanity_chack])
prediction = best_model.predict(x_sanity)

print("\n sanity check")
for text, pred in zip(sanity_chack, prediction):
    print("input", text)
    print("predicted", pred)


print("\n--- ERROR ANALYSIS (5 MISCLASSIFICATIONS) ---")
error_count = 0

for text, true_label, pred_label in zip(X_test, y_test, best_preds):
    if true_label != pred_label:
        error_count += 1
        print(f"Error {error_count}:")
        print(f" Text: {text}")
        print(f" True Intent: {true_label}")
        print(f" Predicted Intent: {pred_label}\n")
        if error_count == 5:
            break

print("Pattern observed: Short or emotionally overlapping messages share similar words across intents, causing confusion.")

os.makedirs("models", exist_ok=True)
bundle = {"model": best_model, "repr_type": best_repr}
if best_repr == "tfidf":
    bundle["vectorizer"] = vectorizer
else:
    bundle["w2v"] = w2v

joblib.dump(bundle, "models/intent_bundle.joblib")
print("Saved best model bundle to models/intent_bundle.joblib")

