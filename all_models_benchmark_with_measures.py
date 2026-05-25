# ============================================================
# Unified Experiment: Beyond Accuracy Model Selection Benchmark
# Arabic News Text Classification
# ============================================================
# Models:
# 1. RBF-SVM + TF-IDF
# 2. Linear SVM + TF-IDF
# 3. Logistic Regression + TF-IDF
# 4. Naive Bayes + TF-IDF
# 5. DNN + learned embeddings
# 6. CNN-LSTM + learned embeddings
# 7. Pretrained multilingual sentence embeddings + Logistic Regression
# 8. AraBERT fine-tuned for classification
# 9. GPT-2-medium fine-tuned for classification
# ============================================================

# -----------------------------
# 0. Install Dependencies
# -----------------------------
# pip install -U numpy pandas matplotlib scikit-learn nltk tensorflow joblib
# pip install -U sentence-transformers
# pip install -U transformers accelerate datasets evaluate torch

# -----------------------------
# 1. Imports
# -----------------------------
import sys

# Workaround for Torch/SymPy issue in some runtimes. Keep before torch/transformers.
try:
    for module in list(sys.modules.keys()):
        if module.startswith("sympy"):
            del sys.modules[module]
    import sympy
    import sympy.printing
    sys.modules["sympy"].printing = sympy.printing
except Exception as e:
    print("SymPy workaround skipped:", e)

import os
import re
import random
import warnings
import hashlib
import time
import gc
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import nltk
from nltk.stem.isri import ISRIStemmer
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

import joblib

try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    psutil = None
    PSUTIL_AVAILABLE = False
    print("psutil unavailable: peak RSS memory will be approximated with tracemalloc only.")

try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.layers import (
        Input,
        Embedding,
        GlobalAveragePooling1D,
        Dense,
        Conv1D,
        MaxPooling1D,
        Dropout,
        LSTM,
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    TF_AVAILABLE = True
except Exception as e:
    TF_AVAILABLE = False
    print("TensorFlow unavailable:", e)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception as e:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("sentence-transformers unavailable:", e)

try:
    import torch
    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
        TrainingArguments,
        Trainer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
    )
    TRANSFORMERS_AVAILABLE = True
except Exception as e:
    TRANSFORMERS_AVAILABLE = False
    print("transformers/torch unavailable:", e)

warnings.filterwarnings("ignore")

# -----------------------------
# 2. Configuration
# -----------------------------
SEED = 5
DATA_PATH = r"C:\PythonProjects\ArabicTextClassification\arabic_dataset_classifiction.csv"
TEXT_COLUMN = "text"
LABEL_COLUMN = "targe"

OUTPUT_DIR = Path("arabic_text_classification_outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = OUTPUT_DIR / "models"
EMBEDDING_CACHE_DIR = OUTPUT_DIR / "embedding_cache"
for d in [OUTPUT_DIR, FIGURE_DIR, MODEL_DIR, EMBEDDING_CACHE_DIR]:
    d.mkdir(exist_ok=True, parents=True)

# Run flags. Set each model to True/False independently.
# If a flag is True, that model will run. If False, it will be skipped.
RUN_SVM_RBF_TFIDF = True
RUN_LINEAR_SVM_TFIDF = True
RUN_LOGISTIC_REGRESSION_TFIDF = True
RUN_NAIVE_BAYES_TFIDF = True
RUN_DNN = True
RUN_CNN_LSTM = True
RUN_PRETRAINED_EMBEDDINGS_LOGREG = True
RUN_ARABERT = False
RUN_GPT2_MEDIUM = False

# Set this to True for a fast local debugging run.
# It automatically reduces samples and GPT-2 training size.
DEBUG_MODE = False

SAMPLES_PER_CLASS = 10000
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

TFIDF_MAX_FEATURES = 5000

MAX_NB_WORDS = 20000
MAX_SEQUENCE_LENGTH = 300
EMBEDDING_DIM = 50
BATCH_SIZE = 128
EPOCHS = 15

PRETRAINED_EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PRETRAINED_EMBEDDING_BATCH_SIZE = 64

ARABERT_MODEL_NAME = "aubmindlab/bert-base-arabertv02"
ARABERT_MAX_LENGTH = 256
ARABERT_BATCH_SIZE = 8
ARABERT_GRADIENT_ACCUMULATION_STEPS = 2
ARABERT_EPOCHS = 5
ARABERT_LEARNING_RATE = 2e-5
ARABERT_WEIGHT_DECAY = 0.01

# AraBERT debugging limits. Keep None for full TACC run.
MAX_TRAIN_SAMPLES_ARABERT = None
MAX_VAL_SAMPLES_ARABERT = None
MAX_TEST_SAMPLES_ARABERT = None

GPT2_MODEL_NAME = "gpt2-medium"
GPT2_MAX_LENGTH = 256
GPT2_BATCH_SIZE = 4
GPT2_GRADIENT_ACCUMULATION_STEPS = 4
GPT2_EPOCHS = 10
GPT2_LEARNING_RATE = 2e-5
GPT2_WEIGHT_DECAY = 0.01

# GPT-2 debugging limits. Keep None for full TACC run.
MAX_TRAIN_SAMPLES_GPT2 = None
MAX_VAL_SAMPLES_GPT2 = None
MAX_TEST_SAMPLES_GPT2 = None

if DEBUG_MODE:
    print("DEBUG_MODE is ON. Using reduced dataset and reduced GPT-2 samples.")
    SAMPLES_PER_CLASS = 500
    EPOCHS = 2
    GPT2_EPOCHS = 1
    MAX_TRAIN_SAMPLES_GPT2 = 200
    MAX_VAL_SAMPLES_GPT2 = 100
    MAX_TEST_SAMPLES_GPT2 = 100

    ARABERT_EPOCHS = 1
    MAX_TRAIN_SAMPLES_ARABERT = 200
    MAX_VAL_SAMPLES_ARABERT = 100
    MAX_TEST_SAMPLES_ARABERT = 100

# -----------------------------
# 3. Reproducibility
# -----------------------------
def set_all_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if TF_AVAILABLE:
        tf.random.set_seed(seed)
    if TRANSFORMERS_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


set_all_seeds(SEED)

# -----------------------------
# 4. Utility Functions
# -----------------------------
def download_nltk_resources():
    nltk.download("stopwords", quiet=True)


def find_dataset_file(data_path):
    candidates = [
        data_path,
        "./arabic_dataset_classifiction.csv",
        "/content/arabic_dataset_classifiction.csv",
        "/mnt/data/arabic_dataset_classifiction.csv",
        "/content/arabic_text_classification_outputs/balanced_dataset.csv",
        "arabic_text_classification_outputs/balanced_dataset.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    for pattern in ["arabic_dataset_classifiction.csv", "balanced_dataset.csv"]:
        matches = list(Path(".").rglob(pattern))
        if matches:
            return str(matches[0])

    raise FileNotFoundError(
        "Dataset not found. Provide arabic_dataset_classifiction.csv or balanced_dataset.csv."
    )


def load_dataset(data_path):
    path = find_dataset_file(data_path)
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path)

    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Expected columns '{TEXT_COLUMN}' and '{LABEL_COLUMN}', found {df.columns.tolist()}"
        )

    df = df[[TEXT_COLUMN, LABEL_COLUMN]].dropna().reset_index(drop=True)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str)

    # Remove accidental repeated header rows inside the file.
    df = df[df[TEXT_COLUMN].str.lower() != TEXT_COLUMN.lower()].reset_index(drop=True)
    df = df[df[LABEL_COLUMN].str.lower() != LABEL_COLUMN.lower()].reset_index(drop=True)

    return df


def validate_multiclass_dataset(df):
    if df[LABEL_COLUMN].nunique() < 2:
        raise ValueError(f"Dataset contains one class only:\n{df[LABEL_COLUMN].value_counts()}")


def print_dataset_statistics(df, title="Dataset Statistics"):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    lengths = df[TEXT_COLUMN].str.split().str.len()
    print(f"Number of documents: {len(df):,}")
    print(f"Number of words: {lengths.sum():,}")
    print(f"Average document length: {lengths.mean():.2f} words")
    print(f"Maximum document length: {lengths.max():,} words")
    print(f"Number of classes: {df[LABEL_COLUMN].nunique()}")
    print("\nClass distribution:")
    print(df[LABEL_COLUMN].value_counts())


def balance_dataset(df, samples_per_class, seed=SEED):
    parts = []
    for label, group in df.groupby(LABEL_COLUMN):
        n = min(samples_per_class, len(group))
        parts.append(group.sample(n=n, random_state=seed))
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def normalize_arabic(text):
    text = str(text)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)
    text = re.sub(r"ـ", "", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ئ", "ي", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_arabic_text(text, remove_stopwords=True, stem=True):
    text = normalize_arabic(text)
    words = text.split()
    if remove_stopwords:
        words = [w for w in words if w not in ARABIC_STOPWORDS]
    if stem:
        words = [STEMMER.stem(w) for w in words]
    return " ".join(words)


def safe_name(name):
    return (
        str(name)
        .lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("/", "_")
        .replace("-", "_")
        .replace(":", "_")
    )


def get_file_size_mb(path):
    """Return file or directory size in MB."""
    path = Path(path)
    if not path.exists():
        return np.nan

    if path.is_file():
        return path.stat().st_size / (1024 * 1024)

    total = 0
    for root, _, files in os.walk(path):
        for filename in files:
            fp = Path(root) / filename
            if fp.exists():
                total += fp.stat().st_size
    return total / (1024 * 1024)


def get_process_memory_mb():
    """Return current process RSS memory in MB when psutil is available."""
    if not PSUTIL_AVAILABLE:
        return np.nan
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


class ResourceTracker:
    """
    Lightweight resource tracker.

    Notes:
    - tracemalloc tracks Python-level allocated memory.
    - RSS memory is process-level memory when psutil is available.
    - Peak Memory (MB) below uses the larger of tracemalloc peak and RSS increase.
      This is a practical cross-platform approximation, not a perfect hardware-level profiler.
    """
    def __enter__(self):
        gc.collect()
        self.start_rss_mb = get_process_memory_mb()
        tracemalloc.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.end_rss_mb = get_process_memory_mb()

        self.tracemalloc_peak_mb = peak / (1024 * 1024)

        if not np.isnan(self.start_rss_mb) and not np.isnan(self.end_rss_mb):
            self.rss_increase_mb = max(0.0, self.end_rss_mb - self.start_rss_mb)
            self.peak_memory_mb = max(self.tracemalloc_peak_mb, self.rss_increase_mb)
            self.rss_after_mb = self.end_rss_mb
        else:
            self.rss_increase_mb = np.nan
            self.peak_memory_mb = self.tracemalloc_peak_mb
            self.rss_after_mb = np.nan


def add_operational_metrics(
    result,
    training_time_s=np.nan,
    inference_time_s=np.nan,
    n_test_docs=None,
    model_size_mb=np.nan,
    peak_memory_mb=np.nan,
    parameter_count=np.nan,
):
    """Attach measured practical metrics to a result dictionary."""
    if n_test_docs is None or n_test_docs == 0 or pd.isna(inference_time_s):
        inference_time_per_doc_ms = np.nan
    else:
        inference_time_per_doc_ms = (inference_time_s / n_test_docs) * 1000

    result["Training Time (s)"] = training_time_s
    result["Inference Time (s)"] = inference_time_s
    result["Inference Time / Doc (ms)"] = inference_time_per_doc_ms
    result["Model Size (MB)"] = model_size_mb
    result["Peak Memory (MB)"] = peak_memory_mb
    result["Number of Parameters"] = parameter_count
    return result


def count_sklearn_parameters(model):
    """
    Approximate parameter/footprint count for fitted sklearn pipelines.

    For linear models, this includes coefficients/intercepts and vocabulary size.
    For SVM-RBF, this includes support vectors, dual coefficients, intercepts,
    and vocabulary size. This is a practical model-footprint proxy.
    """
    total = 0

    if hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            total += count_sklearn_parameters(step)
        return total

    if hasattr(model, "vocabulary_"):
        total += len(model.vocabulary_)

    if hasattr(model, "coef_"):
        total += np.asarray(model.coef_).size

    if hasattr(model, "intercept_"):
        total += np.asarray(model.intercept_).size

    if hasattr(model, "feature_log_prob_"):
        total += np.asarray(model.feature_log_prob_).size

    if hasattr(model, "class_log_prior_"):
        total += np.asarray(model.class_log_prior_).size

    if hasattr(model, "support_vectors_"):
        total += np.asarray(model.support_vectors_).size

    if hasattr(model, "dual_coef_"):
        total += np.asarray(model.dual_coef_).size

    return int(total)


def count_torch_parameters(model):
    return int(sum(p.numel() for p in model.parameters()))


def text_fingerprint(texts, extra=""):
    """Create a short fingerprint to prevent stale embedding-cache reuse."""
    h = hashlib.md5()
    h.update(str(extra).encode("utf-8"))
    for t in texts:
        h.update(str(t).encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def get_embedding_cache_path(split_name, texts, model_name):
    fingerprint = text_fingerprint(
        texts,
        extra=f"{split_name}|{model_name}|seed={SEED}|spc={SAMPLES_PER_CLASS}",
    )
    model_tag = safe_name(model_name)
    return EMBEDDING_CACHE_DIR / f"{split_name}_{model_tag}_seed{SEED}_spc{SAMPLES_PER_CLASS}_{fingerprint}.npy"


def plot_history(history, model_name):
    hd = history.history
    acc_key = "accuracy" if "accuracy" in hd else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in hd else "val_acc"

    plt.figure()
    plt.plot(hd[acc_key], label="Train Accuracy")
    plt.plot(hd[val_acc_key], label="Validation Accuracy")
    plt.title(f"{model_name}: Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{safe_name(model_name)}_accuracy.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(hd["loss"], label="Train Loss")
    plt.plot(hd["val_loss"], label="Validation Loss")
    plt.title(f"{model_name}: Loss per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{safe_name(model_name)}_loss.png", dpi=300)
    plt.close()


def plot_confusion_matrix(cm, class_names, model_name):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"{model_name}: Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)

    threshold = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / f"{safe_name(model_name)}_confusion_matrix.png", dpi=300)
    plt.close()


def evaluate_predictions(y_true, y_pred, class_names, model_name):
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print("\n" + "=" * 70)
    print(f"{model_name} Evaluation")
    print("=" * 70)
    print(f"Accuracy:            {acc:.4f}")
    print(f"Macro Precision:     {p_macro:.4f}")
    print(f"Macro Recall:        {r_macro:.4f}")
    print(f"Macro F1:            {f_macro:.4f}")
    print(f"Weighted Precision:  {p_weighted:.4f}")
    print(f"Weighted Recall:     {r_weighted:.4f}")
    print(f"Weighted F1:         {f_weighted:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, model_name)

    return {
        "Model": model_name,
        "Accuracy": acc,
        "Macro Precision": p_macro,
        "Macro Recall": r_macro,
        "Macro F1": f_macro,
        "Weighted Precision": p_weighted,
        "Weighted Recall": r_weighted,
        "Weighted F1": f_weighted,
    }


def evaluate_neural_model(model, x_test, y_test_categorical, y_test_labels, class_names, model_name):
    probs = model.predict(x_test, verbose=0)
    preds = np.argmax(probs, axis=1)
    res = evaluate_predictions(y_test_labels, preds, class_names, model_name)
    try:
        res["AUC_OVR"] = roc_auc_score(y_test_categorical, probs, multi_class="ovr")
    except Exception:
        res["AUC_OVR"] = np.nan
    return res


def create_latex_results_table(df, output_path):
    table_df = df.copy()
    numeric_cols = table_df.select_dtypes(include=[np.number]).columns
    table_df[numeric_cols] = table_df[numeric_cols].round(4)
    output_path.write_text(table_df.to_latex(index=False, escape=False), encoding="utf-8")


def get_or_create_sentence_embeddings(texts, model_name, cache_path, batch_size=64):
    texts = list(texts)
    if cache_path.exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            print(f"Loading cached embeddings: {cache_path}")
            return emb
        print(
            f"Cache shape mismatch for {cache_path}. Expected {len(texts)} rows, found {emb.shape[0]}. Recomputing."
        )

    if not SENTENCE_TRANSFORMERS_AVAILABLE:
        raise ImportError("Install sentence-transformers first.")

    model = SentenceTransformer(model_name)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    np.save(cache_path, emb)
    return emb


def stratified_subsample(df, max_samples, label_column=LABEL_COLUMN, seed=SEED):
    if max_samples is None:
        return df.reset_index(drop=True)
    n_classes = df[label_column].nunique()
    spc = max(1, max_samples // n_classes)
    return (
        df.groupby(label_column, group_keys=False)
        .apply(lambda x: x.sample(min(len(x), spc), random_state=seed))
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def require_tf_for_model(model_name):
    if not TF_AVAILABLE:
        raise ImportError(f"TensorFlow is unavailable. Cannot run {model_name}.")

# -----------------------------
# 5. Load Dataset and Shared Split
# -----------------------------
download_nltk_resources()
ARABIC_STOPWORDS = set(stopwords.words("arabic"))
STEMMER = ISRIStemmer()

raw_df = load_dataset(DATA_PATH)
print_dataset_statistics(raw_df, "Original Dataset Statistics")
validate_multiclass_dataset(raw_df)

counts = raw_df[LABEL_COLUMN].value_counts()
if counts.min() != counts.max() or len(raw_df) > SAMPLES_PER_CLASS * raw_df[LABEL_COLUMN].nunique():
    balanced_df = balance_dataset(raw_df, SAMPLES_PER_CLASS, SEED)
else:
    balanced_df = raw_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

print_dataset_statistics(balanced_df, "Balanced Dataset Statistics")
balanced_df.to_csv(OUTPUT_DIR / "balanced_dataset.csv", index=False)

train_full_df, test_df = train_test_split(
    balanced_df,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=balanced_df[LABEL_COLUMN],
)
train_full_df = train_full_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

train_text_raw = train_full_df[TEXT_COLUMN].astype(str).reset_index(drop=True)
test_text_raw = test_df[TEXT_COLUMN].astype(str).reset_index(drop=True)
train_labels_raw = train_full_df[LABEL_COLUMN].astype(str).reset_index(drop=True)
test_labels_raw = test_df[LABEL_COLUMN].astype(str).reset_index(drop=True)

label_encoder = LabelEncoder()
label_encoder.fit(train_labels_raw)
class_names = list(label_encoder.classes_)
N_CLASSES = len(class_names)
train_y_labels = label_encoder.transform(train_labels_raw)
test_y_labels = label_encoder.transform(test_labels_raw)

if TF_AVAILABLE:
    train_y_categorical = to_categorical(train_y_labels, N_CLASSES)
    test_y_categorical = to_categorical(test_y_labels, N_CLASSES)
else:
    train_y_categorical = None
    test_y_categorical = None

print("\nShared train size:", len(train_full_df))
print("Shared test size:", len(test_df))
print("Class names:", class_names)

all_results = []

# -----------------------------
# 6. Explicit Stratified Neural Validation Split
# -----------------------------
# This replaces Keras validation_split and makes validation comparable/reproducible.
if RUN_DNN or RUN_CNN_LSTM:
    require_tf_for_model("DNN/CNN-LSTM")

    train_nn_df, val_nn_df = train_test_split(
        train_full_df,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_full_df[LABEL_COLUMN],
    )
    train_nn_df = train_nn_df.reset_index(drop=True)
    val_nn_df = val_nn_df.reset_index(drop=True)

    train_nn_text = train_nn_df[TEXT_COLUMN].astype(str).apply(normalize_arabic)
    val_nn_text = val_nn_df[TEXT_COLUMN].astype(str).apply(normalize_arabic)
    test_text_neural = test_text_raw.apply(normalize_arabic)

    train_nn_labels = label_encoder.transform(train_nn_df[LABEL_COLUMN].astype(str))
    val_nn_labels = label_encoder.transform(val_nn_df[LABEL_COLUMN].astype(str))
    train_nn_y_cat = to_categorical(train_nn_labels, N_CLASSES)
    val_nn_y_cat = to_categorical(val_nn_labels, N_CLASSES)

    keras_tokenizer = Tokenizer(
        num_words=MAX_NB_WORDS,
        char_level=False,
        filters="”،,.:!\"~{#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n",
    )
    keras_tokenizer.fit_on_texts(train_nn_text)

    train_sequences = keras_tokenizer.texts_to_sequences(train_nn_text)
    val_sequences = keras_tokenizer.texts_to_sequences(val_nn_text)
    test_sequences = keras_tokenizer.texts_to_sequences(test_text_neural)

    x_train_seq = pad_sequences(train_sequences, maxlen=MAX_SEQUENCE_LENGTH)
    x_val_seq = pad_sequences(val_sequences, maxlen=MAX_SEQUENCE_LENGTH)
    x_test_seq = pad_sequences(test_sequences, maxlen=MAX_SEQUENCE_LENGTH)

    # Correct Zipf plot: frequency should be sorted by rank.
    word_counts = np.array(sorted(keras_tokenizer.word_counts.values(), reverse=True))
    if len(word_counts) > 0:
        plt.figure()
        plt.plot(np.arange(1, len(word_counts) + 1), np.log10(word_counts))
        plt.title("Zipf's Law: Log Word Frequency by Rank")
        plt.xlabel("Word Rank")
        plt.ylabel("Log10 Frequency")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "zipfs_law.png", dpi=300)
        plt.close()
else:
    x_train_seq = x_val_seq = x_test_seq = None
    train_nn_y_cat = val_nn_y_cat = None

# -----------------------------
# 7. DNN
# -----------------------------
def build_dnn_model():
    inp = Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")
    emb = Embedding(
        MAX_NB_WORDS,
        EMBEDDING_DIM,
        input_length=MAX_SEQUENCE_LENGTH,
        trainable=True,
    )(inp)
    avg = GlobalAveragePooling1D()(emb)
    out = Dense(N_CLASSES, activation="softmax")(avg)
    model = Model(inp, out, name="DNN_Embedding_AveragePooling")
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


if RUN_DNN:
    require_tf_for_model("DNN")
    dnn_model = build_dnn_model()
    dnn_callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(
            str(MODEL_DIR / "best_dnn_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    with ResourceTracker() as rt:
        start_train = time.perf_counter()
        hist = dnn_model.fit(
            x_train_seq,
            train_nn_y_cat,
            validation_data=(x_val_seq, val_nn_y_cat),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=dnn_callbacks,
            verbose=1,
        )
        training_time = time.perf_counter() - start_train

        start_infer = time.perf_counter()
        probs = dnn_model.predict(x_test_seq, verbose=0)
        inference_time = time.perf_counter() - start_infer

    plot_history(hist, "DNN")
    preds = np.argmax(probs, axis=1)
    result = evaluate_predictions(test_y_labels, preds, class_names, "DNN")
    try:
        result["AUC_OVR"] = roc_auc_score(test_y_categorical, probs, multi_class="ovr")
    except Exception:
        result["AUC_OVR"] = np.nan

    model_path = MODEL_DIR / "final_dnn_model.keras"
    dnn_model.save(model_path)

    result = add_operational_metrics(
        result,
        training_time_s=training_time,
        inference_time_s=inference_time,
        n_test_docs=len(test_df),
        model_size_mb=get_file_size_mb(model_path),
        peak_memory_mb=rt.peak_memory_mb,
        parameter_count=dnn_model.count_params(),
    )
    all_results.append(result)

# -----------------------------
# 8. CNN-LSTM
# -----------------------------
def build_cnn_lstm_model():
    inp = Input(shape=(MAX_SEQUENCE_LENGTH,), dtype="int32")
    emb = Embedding(
        MAX_NB_WORDS,
        EMBEDDING_DIM,
        input_length=MAX_SEQUENCE_LENGTH,
        trainable=True,
    )(inp)
    x = Conv1D(64, 5, activation="relu")(emb)
    x = MaxPooling1D(pool_size=5)(x)
    x = Dropout(0.5)(x)
    x = Conv1D(64, 5, activation="relu")(x)
    x = MaxPooling1D(pool_size=5)(x)
    x = Dropout(0.3)(x)
    x = LSTM(32)(x)
    out = Dense(N_CLASSES, activation="softmax")(x)
    model = Model(inp, out, name="CNN_LSTM")
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


if RUN_CNN_LSTM:
    require_tf_for_model("CNN-LSTM")
    cnn_lstm_model = build_cnn_lstm_model()
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        ModelCheckpoint(
            str(MODEL_DIR / "best_cnn_lstm_model.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    with ResourceTracker() as rt:
        start_train = time.perf_counter()
        hist = cnn_lstm_model.fit(
            x_train_seq,
            train_nn_y_cat,
            validation_data=(x_val_seq, val_nn_y_cat),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
        training_time = time.perf_counter() - start_train

        start_infer = time.perf_counter()
        probs = cnn_lstm_model.predict(x_test_seq, verbose=0)
        inference_time = time.perf_counter() - start_infer

    plot_history(hist, "CNN_LSTM")
    preds = np.argmax(probs, axis=1)
    result = evaluate_predictions(test_y_labels, preds, class_names, "CNN-LSTM")
    try:
        result["AUC_OVR"] = roc_auc_score(test_y_categorical, probs, multi_class="ovr")
    except Exception:
        result["AUC_OVR"] = np.nan

    model_path = MODEL_DIR / "final_cnn_lstm_model.keras"
    cnn_lstm_model.save(model_path)

    result = add_operational_metrics(
        result,
        training_time_s=training_time,
        inference_time_s=inference_time,
        n_test_docs=len(test_df),
        model_size_mb=get_file_size_mb(model_path),
        peak_memory_mb=rt.peak_memory_mb,
        parameter_count=cnn_lstm_model.count_params(),
    )
    all_results.append(result)

# -----------------------------
# 9. Classical Models
# -----------------------------
if any([
    RUN_SVM_RBF_TFIDF,
    RUN_LINEAR_SVM_TFIDF,
    RUN_LOGISTIC_REGRESSION_TFIDF,
    RUN_NAIVE_BAYES_TFIDF,
]):
    train_text_classical = train_text_raw.apply(lambda t: preprocess_arabic_text(t, True, True))
    test_text_classical = test_text_raw.apply(lambda t: preprocess_arabic_text(t, True, True))

    classical_models = []

    if RUN_SVM_RBF_TFIDF:
        classical_models.append(
            (
                "SVM_RBF_TFIDF",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)),
                        ("svm", SVC(kernel="rbf", random_state=SEED)),
                    ]
                ),
            )
        )

    if RUN_LINEAR_SVM_TFIDF:
        classical_models.append(
            (
                "Linear_SVM_TFIDF",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)),
                        ("linear_svm", LinearSVC(random_state=SEED)),
                    ]
                ),
            )
        )

    if RUN_LOGISTIC_REGRESSION_TFIDF:
        classical_models.append(
            (
                "Logistic_Regression_TFIDF",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)),
                        (
                            "logreg",
                            LogisticRegression(
                                max_iter=1000,
                                random_state=SEED,
                                multi_class="auto",
                            ),
                        ),
                    ]
                ),
            )
        )

    if RUN_NAIVE_BAYES_TFIDF:
        classical_models.append(
            (
                "Naive_Bayes_TFIDF",
                Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(max_features=TFIDF_MAX_FEATURES)),
                        ("nb", MultinomialNB()),
                    ]
                ),
            )
        )

    for name, pipe in classical_models:
        print("\nTraining", name)

        with ResourceTracker() as rt:
            start_train = time.perf_counter()
            pipe.fit(train_text_classical, train_labels_raw)
            training_time = time.perf_counter() - start_train

            start_infer = time.perf_counter()
            pred_raw = pipe.predict(test_text_classical)
            inference_time = time.perf_counter() - start_infer

        pred = label_encoder.transform(pred_raw)
        result = evaluate_predictions(test_y_labels, pred, class_names, name)

        model_path = MODEL_DIR / f"{safe_name(name)}_pipeline.joblib"
        joblib.dump(pipe, model_path)

        result = add_operational_metrics(
            result,
            training_time_s=training_time,
            inference_time_s=inference_time,
            n_test_docs=len(test_df),
            model_size_mb=get_file_size_mb(model_path),
            peak_memory_mb=rt.peak_memory_mb,
            parameter_count=count_sklearn_parameters(pipe),
        )
        all_results.append(result)

# -----------------------------
# 10. Pretrained Embeddings + Logistic Regression
# -----------------------------
if RUN_PRETRAINED_EMBEDDINGS_LOGREG:
    train_text_pretrained = train_text_raw.apply(normalize_arabic)
    test_text_pretrained = test_text_raw.apply(normalize_arabic)

    train_cache_path = get_embedding_cache_path(
        "train",
        train_text_pretrained,
        PRETRAINED_EMBEDDING_MODEL_NAME,
    )
    test_cache_path = get_embedding_cache_path(
        "test",
        test_text_pretrained,
        PRETRAINED_EMBEDDING_MODEL_NAME,
    )

    clf = LogisticRegression(max_iter=1000, random_state=SEED, multi_class="auto")

    with ResourceTracker() as rt:
        start_train = time.perf_counter()
        x_train_emb = get_or_create_sentence_embeddings(
            train_text_pretrained,
            PRETRAINED_EMBEDDING_MODEL_NAME,
            train_cache_path,
            PRETRAINED_EMBEDDING_BATCH_SIZE,
        )
        clf.fit(x_train_emb, train_labels_raw)
        training_time = time.perf_counter() - start_train

        start_infer = time.perf_counter()
        x_test_emb = get_or_create_sentence_embeddings(
            test_text_pretrained,
            PRETRAINED_EMBEDDING_MODEL_NAME,
            test_cache_path,
            PRETRAINED_EMBEDDING_BATCH_SIZE,
        )
        pred_raw = clf.predict(x_test_emb)
        inference_time = time.perf_counter() - start_infer

    pred = label_encoder.transform(pred_raw)
    result = evaluate_predictions(
        test_y_labels, pred, class_names, "Pretrained_Embeddings_LogReg"
    )

    model_path = MODEL_DIR / "pretrained_embeddings_logreg.joblib"
    joblib.dump(clf, model_path)

    # Include classifier size plus embedding cache files because deployment may require embeddings/model support.
    measured_size_mb = get_file_size_mb(model_path)
    if train_cache_path.exists():
        measured_size_mb += get_file_size_mb(train_cache_path)
    if test_cache_path.exists():
        measured_size_mb += get_file_size_mb(test_cache_path)

    result = add_operational_metrics(
        result,
        training_time_s=training_time,
        inference_time_s=inference_time,
        n_test_docs=len(test_df),
        model_size_mb=measured_size_mb,
        peak_memory_mb=rt.peak_memory_mb,
        parameter_count=count_sklearn_parameters(clf),
    )
    all_results.append(result)


# -----------------------------
# 11. AraBERT Fine-Tuning
# -----------------------------
def run_arabert():
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("Transformers/PyTorch unavailable. Cannot run AraBERT.")

    arabert_dir = MODEL_DIR / "arabert"
    arabert_dir.mkdir(parents=True, exist_ok=True)

    arabert_train_df, arabert_val_df = train_test_split(
        train_full_df,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_full_df[LABEL_COLUMN],
    )
    arabert_test_df = test_df.copy()

    arabert_train_df = stratified_subsample(arabert_train_df, MAX_TRAIN_SAMPLES_ARABERT)
    arabert_val_df = stratified_subsample(arabert_val_df, MAX_VAL_SAMPLES_ARABERT)
    arabert_test_df = stratified_subsample(arabert_test_df, MAX_TEST_SAMPLES_ARABERT)

    arabert_label_encoder = LabelEncoder()
    arabert_label_encoder.fit(train_full_df[LABEL_COLUMN].astype(str))
    arabert_class_names = list(arabert_label_encoder.classes_)

    arabert_train_labels = arabert_label_encoder.transform(
        arabert_train_df[LABEL_COLUMN].astype(str)
    )
    arabert_val_labels = arabert_label_encoder.transform(
        arabert_val_df[LABEL_COLUMN].astype(str)
    )
    arabert_test_labels = arabert_label_encoder.transform(
        arabert_test_df[LABEL_COLUMN].astype(str)
    )

    id2label = {i: label for i, label in enumerate(arabert_class_names)}
    label2id = {label: i for i, label in enumerate(arabert_class_names)}

    tok = AutoTokenizer.from_pretrained(ARABERT_MODEL_NAME)

    def tok_texts(texts):
        normalized = [normalize_arabic(t) for t in list(texts.astype(str))]
        return tok(
            normalized,
            truncation=True,
            max_length=ARABERT_MAX_LENGTH,
            padding=False,
        )

    tr_enc = tok_texts(arabert_train_df[TEXT_COLUMN])
    va_enc = tok_texts(arabert_val_df[TEXT_COLUMN])
    te_enc = tok_texts(arabert_test_df[TEXT_COLUMN])

    class TorchTextDataset(torch.utils.data.Dataset):
        def __init__(self, enc, labels):
            self.enc = enc
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

    tr_ds = TorchTextDataset(tr_enc, arabert_train_labels)
    va_ds = TorchTextDataset(va_enc, arabert_val_labels)
    te_ds = TorchTextDataset(te_enc, arabert_test_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        ARABERT_MODEL_NAME,
        num_labels=N_CLASSES,
        id2label=id2label,
        label2id=label2id,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)

        acc = accuracy_score(labels, preds)
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )

        return {
            "accuracy": acc,
            "macro_precision": p_macro,
            "macro_recall": r_macro,
            "macro_f1": f_macro,
            "weighted_precision": p_weighted,
            "weighted_recall": r_weighted,
            "weighted_f1": f_weighted,
        }

    args_kwargs = dict(
        output_dir=str(arabert_dir / "checkpoints"),
        save_strategy="epoch",
        learning_rate=ARABERT_LEARNING_RATE,
        per_device_train_batch_size=ARABERT_BATCH_SIZE,
        per_device_eval_batch_size=ARABERT_BATCH_SIZE,
        gradient_accumulation_steps=ARABERT_GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=ARABERT_EPOCHS,
        weight_decay=ARABERT_WEIGHT_DECAY,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_dir=str(arabert_dir / "logs"),
        logging_steps=100,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        fp16=torch.cuda.is_available(),
    )

    try:
        args = TrainingArguments(eval_strategy="epoch", **args_kwargs)
    except TypeError:
        args = TrainingArguments(evaluation_strategy="epoch", **args_kwargs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        tokenizer=tok,
        data_collator=DataCollatorWithPadding(tokenizer=tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    with ResourceTracker() as rt:
        start_train = time.perf_counter()
        trainer.train()
        training_time = time.perf_counter() - start_train

        start_infer = time.perf_counter()
        pred_out = trainer.predict(te_ds)
        inference_time = time.perf_counter() - start_infer

    y_pred = np.argmax(pred_out.predictions, axis=1)
    y_true = arabert_test_labels

    result = evaluate_predictions(
        y_true,
        y_pred,
        arabert_class_names,
        "AraBERT_FineTuned",
    )

    result.update(
        {
            "Model Type": "Arabic Pretrained Transformer Encoder",
            "Train Size": len(arabert_train_df),
            "Validation Size": len(arabert_val_df),
            "Test Size": len(arabert_test_df),
            "Model Name": ARABERT_MODEL_NAME,
            "Epochs": ARABERT_EPOCHS,
            "Max Length": ARABERT_MAX_LENGTH,
            "Effective Batch Size": ARABERT_BATCH_SIZE * ARABERT_GRADIENT_ACCUMULATION_STEPS,
        }
    )

    final_model_dir = arabert_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    tok.save_pretrained(str(final_model_dir))

    result = add_operational_metrics(
        result,
        training_time_s=training_time,
        inference_time_s=inference_time,
        n_test_docs=len(arabert_test_df),
        model_size_mb=get_file_size_mb(final_model_dir),
        peak_memory_mb=rt.peak_memory_mb,
        parameter_count=count_torch_parameters(model),
    )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "results_arabert_finetuned.csv",
        index=False,
    )

    return result


if RUN_ARABERT:
    all_results.append(run_arabert())

# -----------------------------
# 12. GPT-2-medium Fine-Tuning
# -----------------------------
def run_gpt2_medium():
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError("Transformers/PyTorch unavailable. Cannot run GPT-2.")

    gpt2_dir = MODEL_DIR / "gpt2_medium"
    gpt2_dir.mkdir(parents=True, exist_ok=True)

    gpt_train_df, gpt_val_df = train_test_split(
        train_full_df,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_full_df[LABEL_COLUMN],
    )
    gpt_test_df = test_df.copy()

    gpt_train_df = stratified_subsample(gpt_train_df, MAX_TRAIN_SAMPLES_GPT2)
    gpt_val_df = stratified_subsample(gpt_val_df, MAX_VAL_SAMPLES_GPT2)
    gpt_test_df = stratified_subsample(gpt_test_df, MAX_TEST_SAMPLES_GPT2)

    gpt_label_encoder = LabelEncoder()
    gpt_label_encoder.fit(train_full_df[LABEL_COLUMN].astype(str))
    gpt_class_names = list(gpt_label_encoder.classes_)
    gpt_train_labels = gpt_label_encoder.transform(gpt_train_df[LABEL_COLUMN].astype(str))
    gpt_val_labels = gpt_label_encoder.transform(gpt_val_df[LABEL_COLUMN].astype(str))
    gpt_test_labels = gpt_label_encoder.transform(gpt_test_df[LABEL_COLUMN].astype(str))

    id2label = {i: label for i, label in enumerate(gpt_class_names)}
    label2id = {label: i for i, label in enumerate(gpt_class_names)}

    tok = AutoTokenizer.from_pretrained(GPT2_MODEL_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tok_texts(texts):
        normalized = [normalize_arabic(t) for t in list(texts.astype(str))]
        return tok(
            normalized,
            truncation=True,
            max_length=GPT2_MAX_LENGTH,
            padding=False,
        )

    tr_enc = tok_texts(gpt_train_df[TEXT_COLUMN])
    va_enc = tok_texts(gpt_val_df[TEXT_COLUMN])
    te_enc = tok_texts(gpt_test_df[TEXT_COLUMN])

    class TorchTextDataset(torch.utils.data.Dataset):
        def __init__(self, enc, labels):
            self.enc = enc
            self.labels = labels

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
            return item

    tr_ds = TorchTextDataset(tr_enc, gpt_train_labels)
    va_ds = TorchTextDataset(va_enc, gpt_val_labels)
    te_ds = TorchTextDataset(te_enc, gpt_test_labels)

    model = AutoModelForSequenceClassification.from_pretrained(
        GPT2_MODEL_NAME,
        num_labels=N_CLASSES,
        id2label=id2label,
        label2id=label2id,
    )
    model.config.pad_token_id = tok.pad_token_id

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        acc = accuracy_score(labels, preds)
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
            labels, preds, average="macro", zero_division=0
        )
        p_weighted, r_weighted, f_weighted, _ = precision_recall_fscore_support(
            labels, preds, average="weighted", zero_division=0
        )
        return {
            "accuracy": acc,
            "macro_precision": p_macro,
            "macro_recall": r_macro,
            "macro_f1": f_macro,
            "weighted_precision": p_weighted,
            "weighted_recall": r_weighted,
            "weighted_f1": f_weighted,
        }

    args_kwargs = dict(
        output_dir=str(gpt2_dir / "checkpoints"),
        save_strategy="epoch",
        learning_rate=GPT2_LEARNING_RATE,
        per_device_train_batch_size=GPT2_BATCH_SIZE,
        per_device_eval_batch_size=GPT2_BATCH_SIZE,
        gradient_accumulation_steps=GPT2_GRADIENT_ACCUMULATION_STEPS,
        num_train_epochs=GPT2_EPOCHS,
        weight_decay=GPT2_WEIGHT_DECAY,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_dir=str(gpt2_dir / "logs"),
        logging_steps=100,
        save_total_limit=2,
        report_to="none",
        seed=SEED,
        fp16=torch.cuda.is_available(),
    )

    try:
        args = TrainingArguments(eval_strategy="epoch", **args_kwargs)
    except TypeError:
        args = TrainingArguments(evaluation_strategy="epoch", **args_kwargs)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        tokenizer=tok,
        data_collator=DataCollatorWithPadding(tokenizer=tok),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    with ResourceTracker() as rt:
        start_train = time.perf_counter()
        trainer.train()
        training_time = time.perf_counter() - start_train

        start_infer = time.perf_counter()
        pred_out = trainer.predict(te_ds)
        inference_time = time.perf_counter() - start_infer

    y_pred = np.argmax(pred_out.predictions, axis=1)
    y_true = gpt_test_labels

    result = evaluate_predictions(y_true, y_pred, gpt_class_names, "GPT2_Medium_FineTuned")
    result.update(
        {
            "Model Type": "GPT-family Generative Transformer",
            "Train Size": len(gpt_train_df),
            "Validation Size": len(gpt_val_df),
            "Test Size": len(gpt_test_df),
            "Model Name": GPT2_MODEL_NAME,
            "Epochs": GPT2_EPOCHS,
            "Max Length": GPT2_MAX_LENGTH,
            "Effective Batch Size": GPT2_BATCH_SIZE * GPT2_GRADIENT_ACCUMULATION_STEPS,
        }
    )

    final_model_dir = gpt2_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    tok.save_pretrained(str(final_model_dir))

    result = add_operational_metrics(
        result,
        training_time_s=training_time,
        inference_time_s=inference_time,
        n_test_docs=len(gpt_test_df),
        model_size_mb=get_file_size_mb(final_model_dir),
        peak_memory_mb=rt.peak_memory_mb,
        parameter_count=count_torch_parameters(model),
    )

    pd.DataFrame([result]).to_csv(
        OUTPUT_DIR / "results_gpt2_medium_finetuned.csv",
        index=False,
    )
    return result


if RUN_GPT2_MEDIUM:
    all_results.append(run_gpt2_medium())

# -----------------------------
# 13. Final Results and Model-Selection Map
# -----------------------------
results_df = pd.DataFrame(all_results)

if results_df.empty:
    raise RuntimeError("No models were run. Check RUN_* flags.")

model_type_map = {
    "SVM_RBF_TFIDF": "Classical ML",
    "Linear_SVM_TFIDF": "Classical ML",
    "Logistic_Regression_TFIDF": "Classical ML",
    "Naive_Bayes_TFIDF": "Classical ML",
    "DNN": "Deep Learning",
    "CNN-LSTM": "Deep Learning",
    "Pretrained_Embeddings_LogReg": "Pretrained Embeddings + Classical Classifier",
    "AraBERT_FineTuned": "Arabic Pretrained Transformer Encoder",
    "GPT2_Medium_FineTuned": "GPT-family Generative Transformer",
}

if "Model Type" not in results_df.columns:
    results_df.insert(1, "Model Type", results_df["Model"].map(model_type_map))
else:
    results_df["Model Type"] = results_df.apply(
        lambda r: r["Model Type"]
        if pd.notna(r.get("Model Type", np.nan))
        else model_type_map.get(r["Model"], "Unknown"),
        axis=1,
    )

results_df = results_df.sort_values(by="Macro F1", ascending=False).reset_index(drop=True)

print("\n" + "=" * 70)
print("Final Unified Results Summary")
print("=" * 70)
print(results_df)

results_df.to_csv(OUTPUT_DIR / "classification_results_summary.csv", index=False)
create_latex_results_table(results_df, OUTPUT_DIR / "classification_results_table.tex")

selection_rows = [
    {
        "Model": "SVM_RBF_TFIDF",
        "Model Type": "Classical ML",
        "Training Complexity": "O(n^2 d) to O(n^3)",
        "Inference Complexity": "O(s d)",
        "Memory Complexity": "O(s d)",
        "Cost Rank": 4,
        "Lightweightness Rank": 4,
        "Deployability Rank": 3,
        "Practical Role": "Highest predictive performance, but costlier than linear models",
    },
    {
        "Model": "Linear_SVM_TFIDF",
        "Model Type": "Classical ML",
        "Training Complexity": "O(T n d C)",
        "Inference Complexity": "O(d C)",
        "Memory Complexity": "O(d C)",
        "Cost Rank": 1,
        "Lightweightness Rank": 1,
        "Deployability Rank": 1,
        "Practical Role": "Lightweight and accurate",
    },
    {
        "Model": "Logistic_Regression_TFIDF",
        "Model Type": "Classical ML",
        "Training Complexity": "O(T n d C)",
        "Inference Complexity": "O(d C)",
        "Memory Complexity": "O(d C)",
        "Cost Rank": 1,
        "Lightweightness Rank": 1,
        "Deployability Rank": 1,
        "Practical Role": "Strong lightweight performance-cost trade-off",
    },
    {
        "Model": "Naive_Bayes_TFIDF",
        "Model Type": "Classical ML",
        "Training Complexity": "O(n d)",
        "Inference Complexity": "O(d C)",
        "Memory Complexity": "O(d C)",
        "Cost Rank": 1,
        "Lightweightness Rank": 1,
        "Deployability Rank": 1,
        "Practical Role": "Cheapest and simplest, but lower accuracy",
    },
    {
        "Model": "DNN",
        "Model Type": "Deep Learning",
        "Training Complexity": "O(E n L e)",
        "Inference Complexity": "O(L e)",
        "Memory Complexity": "O(V e + e C)",
        "Cost Rank": 3,
        "Lightweightness Rank": 3,
        "Deployability Rank": 3,
        "Practical Role": "Strong neural baseline",
    },
    {
        "Model": "CNN-LSTM",
        "Model Type": "Deep Learning",
        "Training Complexity": "O(E n L (k e + h^2))",
        "Inference Complexity": "O(L (k e + h^2))",
        "Memory Complexity": "O(V e + h^2 + k h e)",
        "Cost Rank": 5,
        "Lightweightness Rank": 5,
        "Deployability Rank": 4,
        "Practical Role": "Complex architecture with higher cost",
    },
    {
        "Model": "Pretrained_Embeddings_LogReg",
        "Model Type": "Pretrained Embeddings + Classical Classifier",
        "Training Complexity": "O(n P_embed) + O(T n m C)",
        "Inference Complexity": "O(P_embed) + O(m C)",
        "Memory Complexity": "O(P_model + m C)",
        "Cost Rank": 3,
        "Lightweightness Rank": 3,
        "Deployability Rank": 3,
        "Practical Role": "Modern pretrained representation baseline",
    },
    {
        "Model": "AraBERT_FineTuned",
        "Model Type": "Arabic Pretrained Transformer Encoder",
        "Training Complexity": "O(E n L H^2)",
        "Inference Complexity": "O(L H^2)",
        "Memory Complexity": "O(P_model)",
        "Cost Rank": 4,
        "Lightweightness Rank": 4,
        "Deployability Rank": 4,
        "Practical Role": "Arabic-specific pretrained transformer baseline for task-specific classification",
    },
    {
        "Model": "GPT2_Medium_FineTuned",
        "Model Type": "GPT-family Generative Transformer",
        "Training Complexity": "O(E n L H^2)",
        "Inference Complexity": "O(L H^2)",
        "Memory Complexity": "O(P_model)",
        "Cost Rank": 4,
        "Lightweightness Rank": 4,
        "Deployability Rank": 4,
        "Practical Role": "GPT-family baseline with higher cost and larger model footprint",
    },
]

# Table 1: Predictive performance only.
predictive_cols = [
    "Model Type",
    "Model",
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted Precision",
    "Weighted Recall",
    "Weighted F1",
]
predictive_cols = [c for c in predictive_cols if c in results_df.columns]
predictive_df = results_df[predictive_cols].copy()
predictive_df = predictive_df.sort_values(by="Macro F1", ascending=False).reset_index(drop=True)

print("\n" + "=" * 70)
print("Table 1: Predictive Performance")
print("=" * 70)
print(predictive_df)

predictive_df.to_csv(OUTPUT_DIR / "predictive_performance_table.csv", index=False)
create_latex_results_table(predictive_df, OUTPUT_DIR / "predictive_performance_table.tex")


selection_df = pd.DataFrame(selection_rows)

measured_cols = [
    "Model",
    "Accuracy",
    "Macro F1",
    "Weighted F1",
    "Training Time (s)",
    "Inference Time (s)",
    "Inference Time / Doc (ms)",
    "Model Size (MB)",
    "Peak Memory (MB)",
    "Number of Parameters",
]
measured_cols = [c for c in measured_cols if c in results_df.columns]

selection_df = selection_df.merge(
    results_df[measured_cols],
    on="Model",
    how="inner",
)

selection_df = selection_df[
    [
        "Model Type",
        "Model",
        "Accuracy",
        "Macro F1",
        "Weighted F1",
        "Training Time (s)",
        "Inference Time (s)",
        "Inference Time / Doc (ms)",
        "Model Size (MB)",
        "Peak Memory (MB)",
        "Number of Parameters",
        "Training Complexity",
        "Inference Complexity",
        "Memory Complexity",
        "Cost Rank",
        "Lightweightness Rank",
        "Deployability Rank",
        "Practical Role",
    ]
]
selection_df = selection_df.sort_values(by="Macro F1", ascending=False).reset_index(drop=True)

print("\n" + "=" * 70)
print("Table 2: Practical Model-Selection Map")
print("=" * 70)
print(selection_df)

selection_df.to_csv(OUTPUT_DIR / "model_selection_map.csv", index=False)
selection_df.to_csv(OUTPUT_DIR / "practical_model_selection_map.csv", index=False)
create_latex_results_table(selection_df, OUTPUT_DIR / "model_selection_map_table.tex")
create_latex_results_table(selection_df, OUTPUT_DIR / "practical_model_selection_map_table.tex")

joblib.dump(label_encoder, MODEL_DIR / "label_encoder.joblib")

print("\nAll outputs saved to:", OUTPUT_DIR.resolve())
