import json
import random
import csv
import numpy as np
import torch
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

SEED = 42
VAL_FRACTION = 0.10


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


EN_STOP = set(stopwords.words("english"))

def nltk_tokenize(text):
    toks = word_tokenize(text.lower())
    return [t for t in toks if t.isalnum() and t not in EN_STOP]


def load_data(data_dir="data"):
    catalog_raw = json.load(open(f"{data_dir}/catalog.json"))
    catalog = {item["item_id"]: item for item in catalog_raw}
    train = json.load(open(f"{data_dir}/train_gold.json"))
    test = json.load(open(f"{data_dir}/test_queries.json"))
    return catalog, train, test


def split_indices(n, frac=VAL_FRACTION, seed=SEED):
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    val_size = int(frac * n)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    return train_indices, val_indices


def to_str(x):
    if isinstance(x, list):
        return " ".join(str(v) for v in x)
    return str(x or "")


def product_text(m):
    parts = [to_str(m.get("title")), to_str(m.get("store")),
             to_str(m.get("features")), to_str(m.get("description"))]
    return " ".join(p for p in parts if p.strip())


def query_text(reviews, max_words=None):
    """max_words=None: full reviews (BM25). max_words=80: cut each review (dense models)."""
    review_parts = []
    for review in reviews:
        text = to_str(review.get("text", ""))
        words = text.split()
        if max_words is not None:
            words = words[:max_words]
        review_parts.append(" ".join(words))
    return " | ".join(review_parts)


def recall_at_10(run, gold):
    """run: {query_id: [item_ids]}, gold: {query_id: item_id}"""
    scores = []
    for query_id, correct_item in gold.items():
        predictions = run.get(query_id, [])
        scores.append(1 if correct_item in predictions[:10] else 0)
    return sum(scores) / len(scores)

def write_submission(path, test_ids, ranked_item_ids):
    header = ["query_id"] + [f"item_id_{k}" for k in range(1, 11)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for q, ids in zip(test_ids, ranked_item_ids):
            ids = list(ids)[:10]
            assert len(set(ids)) == 10
            w.writerow([q] + ids)

def dense_search(q_emb, doc_emb, k=100, batch=500):
    all_top = []
    for s in range(0, len(q_emb), batch):
        scores = q_emb[s:s+batch] @ doc_emb.T
        top_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
        top_scores = np.take_along_axis(scores, top_idx, axis=1)
        order = np.argsort(-top_scores, axis=1)
        all_top.append(np.take_along_axis(top_idx, order, axis=1))
    return np.vstack(all_top)