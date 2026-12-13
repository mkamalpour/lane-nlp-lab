"""Sparse TF-IDF exploration for unlabeled collections of documents."""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from lane_lab.data.local import read_local_table


def index_corpus(path, text_column):
    frame = read_local_table(path)
    if text_column not in frame.columns:
        raise ValueError(f"Text column not found: {text_column!r}.")
    values = frame[text_column].reset_index(drop=True).dropna()
    if not values.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Text entries must be strings.")
    texts = values.str.strip()
    texts = texts[texts.ne("")]
    if texts.empty:
        raise ValueError("The text column has no usable documents.")
    vectorizer = TfidfVectorizer(max_features=30_000, token_pattern=r"(?u)\b\w+\b")
    vectors = vectorizer.fit_transform(texts)
    return {"texts": texts, "vectorizer": vectorizer, "vectors": vectors}


def search_corpus(corpus, query, limit=10):
    if not query.strip():
        raise ValueError("Enter a search query.")
    vector = corpus["vectorizer"].transform([query])
    similarities = (corpus["vectors"] @ vector.T).tocoo()
    order = np.lexsort((similarities.row, -similarities.data))[:limit]
    matches = corpus["texts"].iloc[similarities.row[order]]
    return pd.DataFrame({
        "Source row": matches.index + 1,
        "Similarity": similarities.data[order].round(4),
        "Text": matches.to_numpy(),
    })


def cluster_corpus(corpus, count, seed):
    texts = corpus["texts"]
    vectors = corpus["vectors"]
    if not 2 <= count <= texts.nunique():
        raise ValueError("Choose between two clusters and the number of distinct documents.")
    model = MiniBatchKMeans(n_clusters=count, random_state=seed, n_init=5)
    assignments = model.fit_predict(vectors)
    vocabulary = corpus["vectorizer"].get_feature_names_out()
    records = []
    for label in np.unique(assignments):
        positions = np.flatnonzero(assignments == label)
        center = model.cluster_centers_[label]
        top = np.argsort(-center, kind="stable")[:8]
        representative = positions[np.argmax(vectors[positions] @ center)]
        records.append({
            "Cluster": int(label) + 1,
            "Documents": len(positions),
            "Top terms": ", ".join(vocabulary[top[center[top] > 0]]),
            "Example": texts.iloc[representative],
        })
    return pd.DataFrame(records)
