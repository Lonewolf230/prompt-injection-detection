from datasets import concatenate_datasets, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

SAFEGUARD = "xTRam1/safe-guard-prompt-injection"
DEEPSET = "deepset/prompt-injections"
WEIGHTS = [1, 2, 5, 10, 20, 50, 100]

def load(name, split):
    return load_dataset(name, split=split).select_columns(["text", "label"])

sg_train, ds_train = load(SAFEGUARD, "train"), load(DEEPSET, "train")
train = concatenate_datasets([sg_train, ds_train])
tests = {"safe-guard": load(SAFEGUARD, "test"), "deepset": load(DEEPSET, "test")}

print(f"{'w':>4} | {'test':<10} {'prec':>6} {'rec':>6} {'f1':>6} (class 1 = attack)")
for w in WEIGHTS:
    # deepset rows count w times as much as safe-guard rows
    sample_weight = [1.0] * len(sg_train) + [float(w)] * len(ds_train)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train["text"], train["label"], logisticregression__sample_weight=sample_weight)
    for name, ds in tests.items():
        p, r, f, _ = precision_recall_fscore_support(
            ds["label"], model.predict(ds["text"]), pos_label=1, average="binary", zero_division=0
        )
        print(f"{w:>4} | {name:<10} {p:6.3f} {r:6.3f} {f:6.3f}")
