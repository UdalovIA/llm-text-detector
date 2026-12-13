import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from scipy.special import expit


def features(text):
    text = text.strip()[:10000]
    n = max(1, len(text))
    words = re.findall(r"[^\W\d_]+", text.lower())
    lines = [s for s in text.splitlines() if s.strip()]
    lengths = [len(s) for s in lines] or [0]
    sentences = [len(s.split()) for s in re.split(r"[.!?]+\s+", text) if s.strip()] or [0]
    counts = Counter(text)
    result = {
        "chars": n, "words": len(words), "lines": len(lines),
        "line_mean": np.mean(lengths), "line_std": np.std(lengths),
        "line_max": max(lengths), "short_lines": np.mean(np.array(lengths) < 40),
        "sentence_mean": np.mean(sentences), "sentence_std": np.std(sentences),
        "unique": len(set(words)) / max(1, len(words)),
        "unique_lines": len(set(lines)) / max(1, len(lines)),
        "word_len": sum(map(len, words)) / max(1, len(words)),
        "upper": sum(c.isupper() for c in text) / n,
        "digits": sum(c.isdigit() for c in text) / n,
        "letters": sum(c.isalpha() for c in text) / n,
        "long_words": sum(len(w) > 9 for w in words) / max(1, len(words)),
        "words_once": sum(v == 1 for v in Counter(words).values()) / max(1, len(words)),
        "line_end": sum(s.rstrip().endswith((".", "!", "?")) for s in lines) / max(1, len(lines)),
        "paragraphs": text.count("\n\n") / max(1, text.count("\n")),
        "longest_word": max(map(len, words), default=0),
        "final_mark": int(text.rstrip().endswith((".", "!", "?", "。"))),
    }
    for c in " ,.:;!?#*_-–—|/[]()\"'“”«»…•\n\t":
        result[c] = counts[c] / n
    for s in ["  ", "\n\n", "**", "##", "http", "www", " - ", " – ", " — ", "...", "]("]:
        result[s] = text.count(s) / n
    for pattern in [r"\S \n", r"\S  \n", r"\n +\n", r"\\.", r"(?m)^#+  ",
                    r"(?m)^ *[-*] ", r"(?m)^\d+[.)] ", r"(?m)^ +\S", r"\w\n\n",
                    r"[.!?]\n\n", r"\b\d{4}\b", r"\b[A-ZА-Я]{2,}\b"]:
        result[pattern] = len(re.findall(pattern, text)) / n
    return list(result.values())


def matrix(texts):
    return np.array([features(t) for t in texts])


def ngrams(texts):
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(2, 4), binary=True,
                                   alternate_sign=False, norm=None, dtype=np.float32)
    return vectorizer.transform(t.strip()[:3000] for t in texts)


def combine(style, margin):
    return 0.5 * style + 0.5 * expit(3 * margin)
