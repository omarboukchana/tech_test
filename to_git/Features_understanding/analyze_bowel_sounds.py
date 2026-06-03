from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import librosa
import librosa.feature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid", context="notebook")

DATA_DIR = Path("OneDrive_1_5-21-2026")
OUT_DIR = Path("analysis_outputs")
TARGET_CLASSES = ["b", "mb", "h"]
PALETTE = {"b": "#1f77b4", "mb": "#d62728", "h": "#2ca02c"}
RANDOM_STATE = 42
_AUDIO_CACHE: dict[tuple[str, int], np.ndarray] = {}


@dataclass
class Segment:
    audio_id: str
    wav_path: Path
    start_time: float
    end_time: float
    label: str
    duration: float


def find_pairs(data_dir: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for wav in sorted(data_dir.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        tsv = wav.with_suffix(".tsv")
        ann = txt if txt.exists() else tsv
        if ann.exists():
            pairs.append((wav, ann))
    if not pairs:
        raise FileNotFoundError(f"No wav/annotation pairs found in {data_dir.resolve()}")
    return pairs


def read_annotations(pairs: list[tuple[Path, Path]]) -> pd.DataFrame:
    rows: list[Segment] = []
    for wav_path, ann_path in pairs:
        df = pd.read_csv(
            ann_path,
            sep="\t",
            names=["start_time", "end_time", "label"],
            comment="#",
            dtype={"start_time": float, "end_time": float, "label": str},
        ).dropna()
        for _, row in df.iterrows():
            start = float(row.start_time)
            end = float(row.end_time)
            rows.append(
                Segment(
                    audio_id=wav_path.stem,
                    wav_path=wav_path,
                    start_time=start,
                    end_time=end,
                    label=str(row.label).strip(),
                    duration=max(0.0, end - start),
                )
            )
    out = pd.DataFrame([s.__dict__ for s in rows])
    out["is_target"] = out["label"].isin(TARGET_CLASSES)
    return out


def interval_union_duration(intervals: list[tuple[float, float]], limit: float) -> float:
    clipped = sorted((max(0.0, s), min(limit, e)) for s, e in intervals if e > s)
    if not clipped:
        return 0.0
    total = 0.0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + cur_e - cur_s


def audio_durations(pairs: list[tuple[Path, Path]]) -> dict[str, float]:
    return {wav.stem: float(librosa.get_duration(path=wav)) for wav, _ in pairs}


def plot_annotation_stats(df: pd.DataFrame) -> None:
    counts = df["label"].value_counts().sort_values(ascending=False)
    colors = [PALETTE.get(label, "#8c8c8c") for label in counts.index]

    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=counts.index, y=counts.values, palette=colors)
    ax.set_title("Segment Count per Class")
    ax.set_xlabel("Class label")
    ax.set_ylabel("Segment count")
    for i, value in enumerate(counts.values):
        ax.text(i, value, str(value), ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "class_segment_counts.png", dpi=150)
    plt.close()

    order = counts.index.tolist()
    plt.figure(figsize=(9, 5))
    ax = sns.boxplot(data=df, x="label", y="duration", order=order, palette={k: PALETTE.get(k, "#8c8c8c") for k in order})
    ax.set_title("Duration Distribution per Class")
    ax.set_xlabel("Class label")
    ax.set_ylabel("Duration (s)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "duration_boxplot_by_class.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, len(TARGET_CLASSES), figsize=(13, 4), sharey=False)
    for ax, label in zip(axes, TARGET_CLASSES):
        values = df.loc[df["label"] == label, "duration"]
        if len(values):
            sns.histplot(values, bins=min(12, max(3, len(values))), ax=ax, color=PALETTE[label], kde=False)
        ax.set_title(f"{label} durations")
        ax.set_xlabel("Duration (s)")
        ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "target_duration_histograms.png", dpi=150)
    plt.close(fig)


def load_segment(row: pd.Series, sr: int, min_seconds: float = 0.25) -> np.ndarray:
    cache_key = (str(row.wav_path), sr)
    if cache_key not in _AUDIO_CACHE:
        _AUDIO_CACHE[cache_key], _ = librosa.load(row.wav_path, sr=sr, mono=True)
    y = _AUDIO_CACHE[cache_key]
    start = int(round(row.start_time * sr))
    end = int(round(row.end_time * sr))
    segment = y[max(0, start) : min(len(y), end)]
    min_len = max(1, int(sr * min_seconds))
    if len(segment) < min_len:
        segment = np.pad(segment, (0, min_len - len(segment)))
    peak = np.max(np.abs(segment)) if len(segment) else 0.0
    if peak > 0:
        segment = segment / peak
    return segment.astype(np.float32)


def fixed_logmel(segment: np.ndarray, sr: int = 16000, n_mels: int = 64, frames: int = 128) -> np.ndarray:
    mel = librosa.feature.melspectrogram(y=segment, sr=sr, n_mels=n_mels, hop_length=512, n_fft=1024, power=2.0)
    logmel = librosa.power_to_db(mel, ref=np.max)
    if logmel.shape[1] < frames:
        logmel = np.pad(logmel, ((0, 0), (0, frames - logmel.shape[1])), mode="constant", constant_values=logmel.min())
    else:
        logmel = logmel[:, :frames]
    logmel = (logmel - logmel.mean()) / (logmel.std() + 1e-6)
    return logmel.astype(np.float32)


class SmallCNN(nn.Module):
    def __init__(self, classes: int, embedding_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding = nn.Linear(64, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        x = self.features(x).flatten(1)
        emb = torch.relu(self.embedding(x))
        return emb if return_embedding else self.classifier(emb)


class SmallCRNN(nn.Module):
    def __init__(self, classes: int, hidden: int = 64):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d((2, 1)),
        )
        self.gru = nn.GRU(input_size=48, hidden_size=hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(hidden * 2, classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        z = self.cnn(x).mean(dim=2).transpose(1, 2)
        out, _ = self.gru(z)
        emb = out.mean(dim=1)
        return emb if return_embedding else self.classifier(emb)


def train_torch_embedder(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int) -> np.ndarray:
    device = torch.device("cpu")
    model = model.to(device)
    x_t = torch.tensor(x[:, None, :, :], dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=min(128, len(y_t)), shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        emb = model(x_t.to(device), return_embedding=True).cpu().numpy()
    return emb


def fallback_acoustic_features(target_df: pd.DataFrame) -> np.ndarray:
    feats = []
    for _, row in target_df.iterrows():
        seg = load_segment(row, sr=16000, min_seconds=0.5)
        mel = fixed_logmel(seg, sr=16000, frames=128)
        mfcc = librosa.feature.mfcc(S=librosa.db_to_power(mel), n_mfcc=20)
        zcr = librosa.feature.zero_crossing_rate(seg).mean()
        rms = librosa.feature.rms(y=seg).mean()
        vec = np.r_[mel.mean(axis=1), mel.std(axis=1), mfcc.mean(axis=1), mfcc.std(axis=1), zcr, rms]
        feats.append(vec)
    return np.vstack(feats).astype(np.float32)


def panns_embeddings(target_df: pd.DataFrame) -> tuple[np.ndarray, str]:
    try:
        from panns_inference import AudioTagging

        checkpoint = Path.home() / "panns_data" / "Cnn14_mAP=0.431.pth"
        if not checkpoint.exists() or checkpoint.stat().st_size < 3e8:
            raise FileNotFoundError(
                f"PANNs CNN14 checkpoint not available locally at {checkpoint}; "
                "automatic Zenodo download was skipped because it was too slow for this run"
            )
        at = AudioTagging(checkpoint_path=str(checkpoint), device="cpu")
        rows = []
        for _, row in target_df.iterrows():
            seg = load_segment(row, sr=32000, min_seconds=1.0)
            rows.append(seg)
        max_len = max(len(x) for x in rows)
        batch = np.stack([np.pad(x, (0, max_len - len(x))) for x in rows]).astype(np.float32)
        embeddings = []
        for start in range(0, len(batch), 64):
            _, emb = at.inference(batch[start : start + 64])
            embeddings.append(emb)
        return np.vstack(embeddings).astype(np.float32), "PANNs CNN14 embeddings"
    except Exception as exc:
        return fallback_acoustic_features(target_df), f"PANNs fallback acoustic features ({type(exc).__name__}: {exc})"


def wav2vec_embeddings(target_df: pd.DataFrame) -> tuple[np.ndarray, str]:
    try:
        from transformers import Wav2Vec2Model, Wav2Vec2Processor

        processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
        model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        device = torch.device("cpu")
        model.to(device).eval()
        segments = [load_segment(row, sr=16000, min_seconds=0.5) for _, row in target_df.iterrows()]
        embeddings = []
        for start in range(0, len(segments), 16):
            chunk = segments[start : start + 16]
            inputs = processor(chunk, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state
            embeddings.append(hidden.mean(dim=1).cpu().numpy())
        return np.vstack(embeddings).astype(np.float32), "facebook/wav2vec2-base mean-pooled last hidden state"
    except Exception as exc:
        return fallback_acoustic_features(target_df), f"Wav2Vec2 fallback acoustic features ({type(exc).__name__}: {exc})"


def yamnet_embeddings(target_df: pd.DataFrame) -> tuple[np.ndarray, str]:
    try:
        import tensorflow as tf
        import tensorflow_hub as hub

        model = hub.load("https://tfhub.dev/google/yamnet/1")
        embeddings = []
        for _, row in target_df.iterrows():
            segment = load_segment(row, sr=16000, min_seconds=0.96)
            waveform = tf.convert_to_tensor(segment, dtype=tf.float32)
            _, frame_embeddings, _ = model(waveform)
            embeddings.append(tf.reduce_mean(frame_embeddings, axis=0).numpy())
        return np.vstack(embeddings).astype(np.float32), "YAMNet TF-Hub frame embeddings mean-pooled over time"
    except Exception as exc:
        return fallback_acoustic_features(target_df), f"YAMNet fallback acoustic features ({type(exc).__name__}: {exc})"


def reduce_2d(features: np.ndarray) -> tuple[np.ndarray, str]:
    features = np.asarray(features, dtype=np.float32)
    if len(features) == 1:
        return np.zeros((1, 2), dtype=np.float32), "single-point"
    scaled = StandardScaler().fit_transform(features)
    try:
        import umap

        n_neighbors = min(10, max(2, len(features) - 1))
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.1, metric="euclidean", random_state=RANDOM_STATE)
        return reducer.fit_transform(scaled), "UMAP"
    except Exception:
        if len(features) >= 4:
            perplexity = min(5, len(features) - 1)
            return TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=RANDOM_STATE).fit_transform(scaled), "t-SNE"
        coords = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(scaled)
        return coords, "PCA"


def plot_feature_space(name: str, features: np.ndarray, labels: list[str], note: str) -> dict[str, float | str | None]:
    coords, reducer_name = reduce_2d(features)
    fig, ax = plt.subplots(figsize=(6, 5))
    for label in TARGET_CLASSES:
        idx = np.array(labels) == label
        if idx.any():
            ax.scatter(coords[idx, 0], coords[idx, 1], s=58, alpha=0.85, label=label, color=PALETTE[label], edgecolor="white", linewidth=0.5)
    ax.set_title(name)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(title="class label")
    fig.tight_layout()
    path = OUT_DIR / f"feature_space_{name.lower().replace(' ', '_').replace('.', '').replace('-', '')}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    sil = None
    if len(set(labels)) > 1 and len(labels) > len(set(labels)):
        try:
            sil = float(silhouette_score(coords, labels))
        except Exception:
            sil = None
    return {"plot": path.name, "reducer": reducer_name, "note": note, "silhouette_2d": sil}


def qualitative_observation(score: float | None) -> str:
    if score is None or math.isnan(score):
        return "insufficient class/sample structure for a reliable separability score"
    if score >= 0.45:
        return "well separated clusters"
    if score >= 0.2:
        return "partially separated with some overlap"
    if score >= 0.0:
        return "mostly overlapping with weak class structure"
    return "strongly overlapping or interleaved classes"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    pairs = find_pairs(DATA_DIR)
    df = read_annotations(pairs)
    durations = audio_durations(pairs)
    df["audio_duration"] = df["audio_id"].map(durations)
    df["wav_path"] = df["wav_path"].map(Path)
    df.to_csv(OUT_DIR / "segments_with_durations.csv", index=False)

    plot_annotation_stats(df)

    counts = df["label"].value_counts().sort_index()
    shares = (counts / counts.sum() * 100).round(2)
    duration_stats = df.groupby("label")["duration"].agg(["count", "min", "max", "mean", "median", "std"]).sort_index()
    duration_stats.to_csv(OUT_DIR / "duration_stats_by_class.csv")

    target_df = df[df["label"].isin(TARGET_CLASSES)].copy().reset_index(drop=True)
    if target_df.empty:
        raise ValueError("No target-class segments found for feature-space plots.")
    le = LabelEncoder()
    y = le.fit_transform(target_df["label"].tolist())
    logmels = np.stack([fixed_logmel(load_segment(row, sr=16000, min_seconds=0.5)) for _, row in target_df.iterrows()])

    feature_notes: dict[str, dict[str, float | str | None]] = {}
    classes_n = len(le.classes_)
    cnn_emb = train_torch_embedder(SmallCNN(classes_n), logmels, y, epochs=8)
    feature_notes["CNN Features"] = plot_feature_space("CNN Features", cnn_emb, target_df["label"].tolist(), "3-layer CNN trained on target segments; penultimate activations")

    panns_emb, panns_note = panns_embeddings(target_df)
    feature_notes["PANNs Features"] = plot_feature_space("PANNs Features", panns_emb, target_df["label"].tolist(), panns_note)

    crnn_emb = train_torch_embedder(SmallCRNN(classes_n), logmels, y, epochs=10)
    feature_notes["CRNN Features"] = plot_feature_space("CRNN Features", crnn_emb, target_df["label"].tolist(), "small CNN-GRU trained on target segments; mean-pooled GRU embeddings")

    wav_emb, wav_note = wav2vec_embeddings(target_df)
    feature_notes["Wav2Vec2 Features"] = plot_feature_space("Wav2Vec2 Features", wav_emb, target_df["label"].tolist(), wav_note)

    yamnet_emb, yamnet_note = yamnet_embeddings(target_df)
    feature_notes["YAMNet Features"] = plot_feature_space("YAMNet Features", yamnet_emb, target_df["label"].tolist(), yamnet_note)

    target_counts = counts.reindex(TARGET_CLASSES).dropna().astype(int)
    majority = int(target_counts.max()) if len(target_counts) else 0
    minority = int(target_counts.min()) if len(target_counts) else 0
    imbalance_ratio = float(majority / minority) if minority else None
    underrepresented = target_counts[target_counts < majority].index.tolist()

    total_audio = sum(durations.values())
    annotated_union = sum(
        interval_union_duration(list(zip(g.start_time, g.end_time)), durations[audio_id])
        for audio_id, g in df.groupby("audio_id")
    )
    class_duration = df.groupby("label")["duration"].sum().sort_index()
    class_duration_pct = (class_duration / total_audio * 100).round(2)

    summary_lines = [
        "# Bowel Sound Dataset EDA & Feature Space Summary",
        "",
        "## Dataset stats",
        f"- Audio files: {len(pairs)}",
        f"- Total audio duration: {total_audio:.2f} s",
        f"- Total segments: {len(df)}",
        f"- Annotated union duration: {annotated_union:.2f} s ({annotated_union / total_audio * 100:.2f}% of audio)",
        f"- Unannotated/silence duration: {max(0.0, total_audio - annotated_union):.2f} s ({max(0.0, total_audio - annotated_union) / total_audio * 100:.2f}% of audio)",
        "",
        "## Class counts",
    ]
    for label, count in counts.items():
        summary_lines.append(f"- `{label}`: {int(count)} segments ({shares[label]:.2f}%), cumulative duration {class_duration[label]:.2f} s ({class_duration_pct[label]:.2f}% of total audio)")
    summary_lines.extend(
        [
            "",
            "## Balance assessment",
            f"- Target-class imbalance ratio: {imbalance_ratio:.2f}" if imbalance_ratio is not None else "- Target-class imbalance ratio: unavailable",
            f"- Assessment: {'imbalanced' if imbalance_ratio and imbalance_ratio > 1.5 else 'roughly balanced'}",
            f"- Underrepresented target classes: {', '.join(f'`{x}`' for x in underrepresented) if underrepresented else 'none'}",
            "",
            "## Target duration stats",
        ]
    )
    for label in TARGET_CLASSES:
        if label in duration_stats.index:
            s = duration_stats.loc[label]
            summary_lines.append(
                f"- `{label}`: min {s['min']:.3f}s, max {s['max']:.3f}s, mean {s['mean']:.3f}s, median {s['median']:.3f}s, std {0.0 if pd.isna(s['std']) else s['std']:.3f}s"
            )
        else:
            summary_lines.append(f"- `{label}`: no samples")
    summary_lines.extend(["", "## Feature space observations"])
    best_name = None
    best_score = -float("inf")
    for name, info in feature_notes.items():
        score = info["silhouette_2d"]
        score_text = "n/a" if score is None else f"{score:.3f}"
        if score is not None and score > best_score:
            best_name, best_score = name, score
        summary_lines.append(
            f"- {name}: {qualitative_observation(score)} (2D silhouette {score_text}; reducer {info['reducer']}; source: {info['note']})."
        )
    recommendation = best_name or "no model"
    summary_lines.extend(
        [
            "",
            "## Recommendation",
            f"- Most separable embedding space by 2D silhouette: {recommendation}. Treat this as exploratory because the dataset is very small and the CNN/CRNN embeddings are trained on the same annotated clips.",
            "",
            "## Generated figures",
            "- `class_segment_counts.png`",
            "- `duration_boxplot_by_class.png`",
            "- `target_duration_histograms.png`",
            "- `feature_space_cnn_features.png`",
            "- `feature_space_panns_features.png`",
            "- `feature_space_crnn_features.png`",
            "- `feature_space_wav2vec2_features.png`",
            "- `feature_space_yamnet_features.png`",
        ]
    )

    markdown = "\n".join(summary_lines) + "\n"
    (OUT_DIR / "summary_report.md").write_text(markdown)
    (OUT_DIR / "feature_space_notes.json").write_text(json.dumps(feature_notes, indent=2))
    print(markdown)


if __name__ == "__main__":
    main()
