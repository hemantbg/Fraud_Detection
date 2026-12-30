import json

import joblib
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split



def read(name):
    return [
        json.loads(line)
        for line in (ROOT / "data" / (name + ".jsonl"))
        .read_text(encoding="utf8")
        .splitlines()
    ]



def train():
    calls = read("calls")
    y = [r["label"] for r in calls]
    
    texts = [
        " ".join(t["text"] for t in r["turns"] if t["speaker"] == "caller")
        for r in calls
    ]

    # TfidfVectorizer().fit_transform()

    # Cosine similarity
    # connected_components()

    # StratifiedGroupKFold()

    # Prepare training data
    # call_model()

    # Word-level TF-IDF
    # TfidfVectorizer(ngram_range=(1, 2))

    # Character-level TF-IDF
    # TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))

    # FeatureUnion()

    # LogisticRegression()

    # make_pipeline()

    # model.fit()

    # model.predict_proba()

    # Fraud score and rule-based detection

    # Model evaluation
    # confusion_matrix()
    # precision_score()
    # recall_score()
    # f1_score()

    pass



if __name__ == "__main__":
    train()

