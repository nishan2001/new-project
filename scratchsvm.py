import csv
import re
import random
from collections import Counter
from typing import List, Tuple, Dict

# ---------------- PREPROCESSING ---------------- #
def clean_text(text: str) -> List[str]:
    text = (text or "").lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # keep only letters & spaces
    return [t for t in text.split() if t]

# ---------------- LOAD DATA (optional standalone use) ---------------- #
def load_dataset(filepath: str) -> Tuple[List[List[str]], List[int]]:
    reviews, labels = [], []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rating_raw = row.get("rating", "").strip()
            try:
                rating = float(rating_raw)
            except:
                continue
            if rating == 3:  # skip neutral
                continue
            label = 1 if rating > 3 else -1  # directly map to +1 / -1
            reviews.append(clean_text(row.get("review_text", "")))
            labels.append(label)
    return reviews, labels

# ---------------- FEATURE EXTRACTION ---------------- #
def build_vocabulary(reviews: List[List[str]], vocab_size: int = 2000) -> Dict[str, int]:
    all_words = []
    for review in reviews:
        all_words.extend(review)
    most_common = Counter(all_words).most_common(vocab_size)
    vocab = {word: i for i, (word, _) in enumerate(most_common)}
    return vocab

def vectorize(review_tokens: List[str], vocab: Dict[str, int]) -> List[int]:
    vec = [0] * len(vocab)
    for w in review_tokens:
        idx = vocab.get(w)
        if idx is not None:
            vec[idx] += 1
    return vec

def vectorize_many(tokenized_reviews: List[List[str]], vocab: Dict[str, int]) -> List[List[int]]:
    return [vectorize(r, vocab) for r in tokenized_reviews]

# ---------------- SIMPLE LINEAR SVM (Scratch) ---------------- #
class SimpleSVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=1000):
        self.lr = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X: List[List[float]], y: List[int]):
        if not X:
            raise ValueError("Empty training data.")
        n_samples, n_features = len(X), len(X[0])
        self.w = [0.0] * n_features
        self.b = 0.0

        for _ in range(self.n_iters):
            for i, x_i in enumerate(X):
                # hinge: y_i * (w·x - b) >= 1
                margin_ok = y[i] * (self._dot(x_i, self.w) - self.b) >= 1
                if margin_ok:
                    # w ← w - lr * (2λw)
                    for j in range(n_features):
                        self.w[j] -= self.lr * (2 * self.lambda_param * self.w[j])
                else:
                    # w ← w - lr * (2λw - y_i * x_i)
                    for j in range(n_features):
                        self.w[j] -= self.lr * (2 * self.lambda_param * self.w[j] - y[i] * x_i[j])
                    self.b -= self.lr * y[i]

    def predict(self, X: List[List[float]]) -> List[int]:
        return [1 if self._dot(x, self.w) - self.b >= 0 else -1 for x in X]

    @staticmethod
    def _dot(v1, v2):
        return sum(a * b for a, b in zip(v1, v2))

# ---------------- METRICS (optional) ---------------- #
def confusion_matrix(y_true, y_pred):
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == -1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == -1 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == -1)
    return tp, tn, fp, fn

def classification_report(y_true, y_pred):
    tp, tn, fp, fn = confusion_matrix(y_true, y_pred)
    accuracy = (tp + tn) / max(1, len(y_true))
    precision = tp / max(1e-10, (tp + fp))
    recall = tp / max(1e-10, (tp + fn))
    f1 = 2 * (precision * recall) / max(1e-10, (precision + recall))
    return accuracy, precision, recall, f1, (tp, tn, fp, fn)
