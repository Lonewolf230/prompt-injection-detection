from datasets import Value, concatenate_datasets, load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SAFEGUARD = "xTRam1/safe-guard-prompt-injection"
DEEPSET = "deepset/prompt-injections"
EXTRA = "neuralchemy/Prompt-injection-dataset"
WEIGHTS = [1, 5, 10, 20, 50]

def load(name, split):
    ds = load_dataset(name, split=split).select_columns(["text", "label"])
    return ds.cast_column("label", Value("int64"))

def fit(parts, deepset_weight, ds_index):
    """parts: list of datasets; the one at ds_index (deepset) gets deepset_weight."""
    train = concatenate_datasets(parts)
    sw = [float(deepset_weight) if i == ds_index else 1.0 for i, p in enumerate(parts) for _ in range(len(p))]
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train["text"], train["label"], logisticregression__sample_weight=sw)
    return model

def f1(model, ds):
    return f1_score(ds["label"], model.predict(ds["text"]), pos_label=1)

sg_train, ds_train, ex_train = load(SAFEGUARD, "train"), load(DEEPSET, "train"), load(EXTRA, "train")
ex_val = load(EXTRA, "validation")
tests = {"safe-guard": load(SAFEGUARD, "test"), "deepset": load(DEEPSET, "test"), "neuralchemy": load(EXTRA, "test")}

# Choose the deepset weight on validation data only: 20% of deepset train held out + neuralchemy validation.
fit_idx, val_idx = train_test_split(range(len(ds_train)), test_size=0.2, random_state=0, stratify=ds_train["label"])
ds_fit, ds_val = ds_train.select(fit_idx), ds_train.select(val_idx)
print("w | deepset-val f1 | neuralchemy-val f1 | mean")
scores = {}
for w in WEIGHTS:
    m = fit([sg_train, ds_fit, ex_train], w, ds_index=1)
    a, b = f1(m, ds_val), f1(m, ex_val)
    scores[w] = (a + b) / 2
    print(f"{w} | {a:.3f} | {b:.3f} | {scores[w]:.3f}")
best = max(scores, key=scores.get)
print("chosen deepset weight:", best)

# Retrain on all deepset train rows with the chosen weight; score test sets once.
model = fit([sg_train, ds_train, ex_train], best, ds_index=1)
for name, ds in tests.items():
    pred = model.predict(ds["text"])
    print(f"\n=== {name} ===")
    print(confusion_matrix(ds["label"], pred))
    print(classification_report(ds["label"], pred, digits=3))
