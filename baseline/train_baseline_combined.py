from datasets import concatenate_datasets, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

SAFEGUARD = "xTRam1/safe-guard-prompt-injection"
DEEPSET = "deepset/prompt-injections"

def load(name, split):
    return load_dataset(name, split=split).select_columns(["text", "label"])

# Train on both; test each test split separately.
train = concatenate_datasets([load(SAFEGUARD, "train"), load(DEEPSET, "train")])
tests = {"safe-guard": load(SAFEGUARD, "test"), "deepset": load(DEEPSET, "test")}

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
