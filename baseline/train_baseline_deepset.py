from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

# Train on deepset; test in-distribution (deepset test) and out-of-distribution (safe-guard test).
train = load_dataset("deepset/prompt-injections", split="train")
tests = {
    "deepset (in-dist)": load_dataset("deepset/prompt-injections", split="test"),
    "safe-guard (OOD)": load_dataset("xTRam1/safe-guard-prompt-injection", split="test"),
}

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    LogisticRegression(max_iter=1000),
)
model.fit(train["text"], train["label"])

for name, ds in tests.items():
    pred = model.predict(ds["text"])
    print(f"\n=== {name} ===")
    print(confusion_matrix(ds["label"], pred))
    print(classification_report(ds["label"], pred, digits=3))
