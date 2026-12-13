import numpy as np
import pandas as pd
from scipy.stats import beta


def bounds(k, n):
    # Три доли входят в одну оценку, поэтому делим уровень ошибки на три.
    a = 0.05 / 6
    low = beta.ppf(a, k, n - k + 1) if k else 0
    high = beta.ppf(1 - a, k + 1, n - k) if k < n else 1
    return low, high


def corrected(q, fpr, tpr):
    return np.clip((q - fpr) / (tpr - fpr), 0, 1)


crawl = pd.read_csv("results/crawl.csv")
top = crawl.loc[crawl.domain != "other", "domain"].value_counts().head(10).index
df = pd.read_csv("results/adapted.csv")
cal = pd.read_csv("results/calibration.csv")
rows = []
for lang, sample in df.groupby("lang"):
    valid = cal[cal.lang == lang]
    fp = valid[valid.label == 0].pred
    tp = valid[valid.label == 1].pred
    fpr, tpr = fp.mean(), tp.mean()
    fl, fh = bounds(fp.sum(), len(fp))
    tl, th = bounds(tp.sum(), len(tp))
    assert fh < tl
    print(lang, "FPR", fpr, "TPR", tpr)
    for year, part in sample.groupby("year"):
        groups = [("all", part)] + list(part[part.domain.isin(top)].groupby("domain"))
        for name, group in groups:
            n = len(group)
            q = group.pred.mean()
            ql, qh = bounds(group.pred.sum(), n)
            rows.append([year, lang, name, n, q, corrected(q, fpr, tpr),
                         corrected(ql, fh, th), corrected(qh, fl, tl)])

out = pd.DataFrame(rows, columns=["year", "lang", "domain", "n_docs", "raw_share",
                                  "corrected_share", "ci_low", "ci_high"])
out.to_csv("cc_share.csv", index=False)
print(out[out.domain == "all"].round(3).to_string(index=False))
