from flask import Flask, jsonify, render_template, request
import pandas as pd
import math

# ----- use your scratch SVM directly -----
from scratchsvm import (
    SimpleSVM, clean_text, build_vocabulary, vectorize, vectorize_many
)

app = Flask(__name__)

# ------------------- Load CSV -------------------
CSV_PATH = "all_restaurant_reviews.csv"   # make sure this exists
DF = pd.read_csv(CSV_PATH)
DF.columns = [c.strip().lower() for c in DF.columns]

# Normalize expected columns
if "restaurant_name" in DF.columns:
    DF.rename(columns={"restaurant_name": "restaurant"}, inplace=True)
if "reviewtext" in DF.columns and "review_text" not in DF.columns:
    DF.rename(columns={"reviewtext": "review_text"}, inplace=True)

# Coerce rating
DF["rating"] = pd.to_numeric(DF.get("rating", 0), errors="coerce").fillna(0).astype(int)

# Build a cleaned_review column for UI examples (from review_text)
def _clean_to_str(text: str) -> str:
    return " ".join(clean_text(str(text or "")))

DF["cleaned_review"] = DF.get("review_text", "").astype(str).map(_clean_to_str)

# For quick sentiment baseline (if SVM unused anywhere), but we WILL use SVM for predictions
DF["sentiment"] = DF["rating"].apply(lambda r: "Positive" if r > 3 else ("Negative" if r < 3 else "Neutral"))

# ------------------- Train SVM at startup -------------------
# Use non-neutral rows only
train_df = DF[DF["rating"] != 3].copy()
tokenized = [clean_text(t) for t in train_df.get("review_text", "").astype(str).tolist()]
y = [1 if r > 3 else -1 for r in train_df["rating"].tolist()]

# Build vocabulary & vectors
VOCAB_SIZE = 3000
VOCAB = build_vocabulary(tokenized, vocab_size=VOCAB_SIZE)
X = vectorize_many(tokenized, VOCAB)

# Train a simple SVM once at startup (adjust epochs if needed)
SVM = SimpleSVM(learning_rate=0.001, lambda_param=0.01, n_iters=500)
if len(X) > 0:
    SVM.fit(X, y)

# ------------------- Helpers -------------------
def summarize_for(name: str):
    name = (name or "").strip().lower()
    if not name:
        return None

    # match by contains for ease
    sub = DF[DF["restaurant"].astype(str).str.lower().str.contains(name, na=False)]
    if sub.empty:
        return None

    total = int(len(sub))
    avg_rating = round(float(sub["rating"].mean()), 2)
    rating_counts = {str(i): int((sub["rating"] == i).sum()) for i in range(1, 6)}
    pos = int((sub["rating"] > 3).sum())
    neg = int((sub["rating"] < 3).sum())

    # examples for UI
    examples_pos = sub[sub["rating"] > 3]["cleaned_review"].head(3).tolist()
    examples_neg = sub[sub["rating"] < 3]["cleaned_review"].head(3).tolist()

    # display the most frequent exact restaurant name
    display_name = sub["restaurant"].value_counts().idxmax()

    return {
        "restaurant": str(display_name),
        "total_reviews": total,
        "average_rating": avg_rating,
        "rating_counts": rating_counts,
        "positive": pos,
        "negative": neg,
        "examples": {"positive": examples_pos, "negative": examples_neg},
    }

def score_restaurant(group: pd.DataFrame) -> dict:
    total = len(group)
    avg_rating = float(group["rating"].mean()) if total else 0.0
    pos_ratio = float((group["rating"] > 3).mean()) if total else 0.0
    # Weighted score out of 5
    score = 0.6 * avg_rating + 0.4 * (pos_ratio * 5.0)
    return {
        "average_rating": round(avg_rating, 2),
        "positive_ratio": round(pos_ratio, 2),
        "total_reviews": int(total),
        "score": round(score, 2),
    }

# ------------------- Routes -------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/restaurants")
def restaurants():
    names = sorted(DF["restaurant"].dropna().astype(str).unique().tolist())
    return jsonify(names)

@app.route("/api/summary")
def summary():
    name = request.args.get("restaurant", "")
    result = summarize_for(name)
    if result is None:
        return jsonify({"error": "Restaurant not found"}), 404
    return jsonify(result)

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.json or {}
    review = str(data.get("review", "")).strip()
    if not review:
        return jsonify({"error": "Empty review"}), 400

    tokens = clean_text(review)
    x_vec = [vectorize(tokens, VOCAB)]
    pred = SVM.predict(x_vec)[0]
    sentiment = "Positive" if pred == 1 else "Negative"
    return jsonify({"review": review, "sentiment": sentiment})

@app.route("/api/recommend")
def recommend():
    # Top N restaurants by (avg rating + positive ratio) score
    try:
        N = int(request.args.get("n", 5))
    except:
        N = 5
    N = max(1, min(50, N))

    recs = []
    for name, group in DF.groupby("restaurant"):
        m = score_restaurant(group)
        recs.append({
            "restaurant": str(name),
            **m
        })

    recs.sort(key=lambda x: x["score"], reverse=True)
    return jsonify(recs[:N])

if __name__ == "__main__":
    # Run: python app.py  -> then open http://127.0.0.1:5000
    app.run(debug=True)
