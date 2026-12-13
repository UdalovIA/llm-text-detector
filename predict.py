import argparse
import csv
import json
import pickle

from threadpoolctl import threadpool_limits

from features import combine, matrix, ngrams


def load_models():
    with open("models/style.pkl", "rb") as f:
        style, _ = pickle.load(f)
    with open("models/chars.pkl", "rb") as f:
        chars, threshold = pickle.load(f)
    return style, chars, threshold


def score_texts(texts, style, chars):
    p = style.predict_proba(matrix(texts))[:, 1]
    return combine(p, chars.decision_function(ngrams(texts)))


def predict(source, target):
    style, chars, threshold = load_models()
    with open(source, encoding="utf-8") as src, open(target, "w", newline="", encoding="utf-8") as dst:
        writer = csv.writer(dst)
        writer.writerow(["id", "score", "pred"])
        batch = []
        for line in src:
            row = json.loads(line)
            batch.append((row["id"], row["text"].strip()[:10000]))
            if len(batch) == 128:
                write_batch(batch, writer, style, chars, threshold)
                batch.clear()
        if batch:
            write_batch(batch, writer, style, chars, threshold)


def write_batch(batch, writer, style, chars, threshold):
    scores = score_texts([text for _, text in batch], style, chars)
    for (key, _), score in zip(batch, scores):
        writer.writerow([key, score, int(score >= threshold)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(1):
        predict(args.input, args.output)
