"""Frozen FinBERT features for Q&A documents, computed on Modal GPUs.

Each document is split into consecutive 510-token windows (no truncation to the
first window). Per window we keep the mean-pooled last hidden state and the
positive/negative/neutral probabilities; windows are then combined into
length-weighted document means plus the dispersion of window-level net tone.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from nlp_project.modal_apps.common import (
    GPU_IMAGE,
    INGEST_IMAGE,
    MODEL_CACHE_MOUNT,
    MODEL_CACHE_VOLUME,
)

MODEL_NAME = "ProsusAI/finbert"
WINDOW_TOKENS = 510
MAX_WINDOWS = 48
DOCS_PER_TASK = 48
DOCS_PATH = f"{MODEL_CACHE_MOUNT}/finbert/qa_docs.parquet"
SHARD_DIR = f"{MODEL_CACHE_MOUNT}/finbert/shards"
MERGED_PATH = f"{MODEL_CACHE_MOUNT}/finbert/finbert_features.npz"
STAT_COLUMNS = ["finbert_pos", "finbert_neg", "finbert_neu", "finbert_net_std", "finbert_windows"]
IMAGE = GPU_IMAGE.pip_install("pyarrow==23.0.1").add_local_python_source("nlp_project")
PREP_IMAGE = INGEST_IMAGE.add_local_python_source("nlp_project")

app = modal.App("nlp-project-embed-calls")


@app.function(
    image=PREP_IMAGE,
    cpu=4.0,
    memory=16384,
    timeout=60 * 60,
    volumes={MODEL_CACHE_MOUNT: MODEL_CACHE_VOLUME},
)
def prepare_docs(call_ids: list[str], dataset: str, revision: str) -> int:
    """Rebuild Q&A text remotely from the pinned Hugging Face snapshot.

    Uses the same call-ID and Q&A-split code as the local pipeline, so only call IDs
    need to cross the network.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    from nlp_project.data.qa_split import split_call
    from nlp_project.data.transcripts import stable_call_id

    wanted = set(call_ids)
    info = HfApi().dataset_info(dataset, revision=revision)
    files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
    ids, texts = [], []
    for filename in files:
        path = hf_hub_download(
            dataset,
            filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=f"{MODEL_CACHE_MOUNT}/huggingface/datasets",
        )
        columns = [
            "symbol",
            "quarter",
            "year",
            "date",
            "content",
            "structured_content",
            "company_id",
        ]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
            for record in batch.to_pylist():
                call_id = stable_call_id(record)
                if call_id in wanted:
                    ids.append(call_id)
                    texts.append(split_call(record["structured_content"] or []).qa_text)
    Path(DOCS_PATH).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"call_id": ids, "qa_text": texts}), DOCS_PATH, compression="zstd")
    MODEL_CACHE_VOLUME.commit()
    return len(ids)


@app.cls(
    image=IMAGE,
    cpu=8.0,
    memory=8192,
    timeout=60 * 60,
    max_containers=60,
    volumes={MODEL_CACHE_MOUNT: MODEL_CACHE_VOLUME},
)
class FinBert:
    @modal.enter()
    def load(self) -> None:
        import os

        import pyarrow.parquet as pq

        MODEL_CACHE_VOLUME.reload()
        docs = pq.read_table(DOCS_PATH).to_pydict()
        self.texts = dict(zip(docs["call_id"], docs["qa_text"], strict=True))

        os.environ["HF_HOME"] = f"{MODEL_CACHE_MOUNT}/huggingface"
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        if self.device == "cuda":
            model = model.half()
        else:
            torch.set_num_threads(os.cpu_count() or 1)
        self.model = model.to(self.device).eval()
        self.labels = {i: label.lower() for i, label in self.model.config.id2label.items()}
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _windows(self, text: str) -> list[list[int]]:
        ids = self.tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        windows = [ids[i : i + WINDOW_TOKENS] for i in range(0, len(ids), WINDOW_TOKENS)]
        if len(windows) > MAX_WINDOWS:
            step = len(windows) / MAX_WINDOWS
            windows = [windows[int(i * step)] for i in range(MAX_WINDOWS)]
        return [w for w in windows if len(w) >= 16] or [ids[:WINDOW_TOKENS] or [0]]

    @modal.method()
    def embed(self, call_ids: list[str]) -> list[dict]:
        return self._embed_docs(call_ids)

    @modal.method()
    def embed_shard(self, task_index: int, call_ids: list[str]) -> int:
        """Embed one batch and persist it to the volume so finished work survives restarts."""
        import numpy as np

        records = self._embed_docs(call_ids)
        path = Path(SHARD_DIR) / f"shard_{task_index:05d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            call_id=np.array([r["call_id"] for r in records]),
            embedding=np.stack([r["embedding"] for r in records]),
            stats=np.array([[r[c] for c in STAT_COLUMNS] for r in records], dtype=np.float32),
            revision=np.array([self.revision or ""]),
        )
        MODEL_CACHE_VOLUME.commit()
        return task_index

    def _embed_docs(self, call_ids: list[str], batch_size: int = 64) -> list[dict]:
        import numpy as np

        docs = [(call_id, self.texts[call_id]) for call_id in call_ids]
        torch = self.torch
        cls_id, sep_id, pad_id = (
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
            self.tokenizer.pad_token_id,
        )
        chunks: list[tuple[int, list[int]]] = []
        for doc_index, (_, text) in enumerate(docs):
            chunks.extend((doc_index, w) for w in self._windows(text))

        embeddings = np.zeros((len(chunks), self.model.config.hidden_size), dtype=np.float32)
        probabilities = np.zeros((len(chunks), len(self.labels)), dtype=np.float32)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i][1]))
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                seqs = [[cls_id, *chunks[i][1], sep_id] for i in batch]
                width = max(len(s) for s in seqs)
                input_ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(seqs), width), dtype=torch.long)
                for row, seq in enumerate(seqs):
                    input_ids[row, : len(seq)] = torch.tensor(seq)
                    mask[row, : len(seq)] = 1
                input_ids, mask = input_ids.to(self.device), mask.to(self.device)
                out = self.model(
                    input_ids=input_ids, attention_mask=mask, output_hidden_states=True
                )
                hidden = out.hidden_states[-1].float()
                weights = mask.unsqueeze(-1).float()
                pooled = (hidden * weights).sum(1) / weights.sum(1)
                embeddings[batch] = pooled.cpu().numpy()
                probabilities[batch] = torch.softmax(out.logits.float(), dim=-1).cpu().numpy()

        label_index = {label: i for i, label in self.labels.items()}
        doc_ids = np.array([c[0] for c in chunks])
        lengths = np.array([len(c[1]) for c in chunks], dtype=np.float32)
        results = []
        for doc_index, (call_id, _) in enumerate(docs):
            rows = doc_ids == doc_index
            w = lengths[rows] / lengths[rows].sum()
            probs = probabilities[rows]
            net = probs[:, label_index["positive"]] - probs[:, label_index["negative"]]
            results.append(
                {
                    "call_id": call_id,
                    "embedding": (w[:, None] * embeddings[rows]).sum(0).astype(np.float16),
                    "finbert_pos": float(w @ probs[:, label_index["positive"]]),
                    "finbert_neg": float(w @ probs[:, label_index["negative"]]),
                    "finbert_neu": float(w @ probs[:, label_index["neutral"]]),
                    "finbert_net_std": float(net.std()) if len(net) > 1 else 0.0,
                    "finbert_windows": int(rows.sum()),
                    "model_revision": self.revision,
                }
            )
        return results


@app.function(
    image=IMAGE,
    cpu=1.0,
    memory=8192,
    timeout=3 * 60 * 60,
    volumes={MODEL_CACHE_MOUNT: MODEL_CACHE_VOLUME},
)
def embed_all(call_ids: list[str], dataset: str, revision: str, docs_per_task: int) -> dict:
    """Run every missing shard remotely, then merge all shards into one file."""
    import numpy as np
    import pyarrow.parquet as pq

    MODEL_CACHE_VOLUME.reload()
    docs_ready = Path(DOCS_PATH).exists() and set(call_ids) <= set(
        pq.read_table(DOCS_PATH, columns=["call_id"])["call_id"].to_pylist()
    )
    if not docs_ready:
        prepared = prepare_docs.remote(call_ids, dataset, revision)
        if prepared != len(call_ids):
            raise RuntimeError(f"Remote text rebuild matched {prepared} of {len(call_ids)} IDs")

    tasks = [call_ids[i : i + docs_per_task] for i in range(0, len(call_ids), docs_per_task)]
    MODEL_CACHE_VOLUME.reload()
    shard_dir = Path(SHARD_DIR)
    missing = [
        (index, ids)
        for index, ids in enumerate(tasks)
        if not (shard_dir / f"shard_{index:05d}.npz").exists()
    ]
    started = time.time()
    print(f"{len(tasks)} shards, {len(missing)} missing", flush=True)
    for done, _ in enumerate(FinBert().embed_shard.starmap(missing, order_outputs=False), 1):
        if done % 25 == 0:
            print(f"{done}/{len(missing)} shards in {time.time() - started:.0f}s", flush=True)

    MODEL_CACHE_VOLUME.reload()
    parts = [np.load(shard_dir / f"shard_{i:05d}.npz") for i in range(len(tasks))]
    merged = {
        "call_id": np.concatenate([p["call_id"] for p in parts]),
        "embedding": np.concatenate([p["embedding"] for p in parts]).astype(np.float16),
        "stats": np.concatenate([p["stats"] for p in parts]),
        "stat_columns": np.array(STAT_COLUMNS),
        "revision": parts[0]["revision"],
    }
    np.savez(MERGED_PATH, **merged)
    MODEL_CACHE_VOLUME.commit()
    return {
        "documents": len(merged["call_id"]),
        "shards": len(tasks),
        "embedded_now": len(missing),
        "seconds": round(time.time() - started, 1),
        "merged_path": MERGED_PATH,
        "revision": str(merged["revision"][0]),
    }


@app.local_entrypoint()
def main(
    rows_path: str = "data/processed/qa_rows.parquet",
    output_path: str = "data/processed/finbert_features.parquet",
    device: str = "cpu",
    docs_per_task: int = DOCS_PER_TASK,
    limit: int = 0,
    persist: bool = True,
) -> None:
    import numpy as np
    import pandas as pd

    from nlp_project.config import load_yaml
    from nlp_project.paths import CONFIG_DIR

    source = load_yaml(CONFIG_DIR / "data.yaml")["sources"]["transcripts"]
    call_ids = pd.read_parquet(rows_path, columns=["call_id"])["call_id"]
    if limit:
        call_ids = call_ids.head(limit)
    output = Path(output_path)
    done = pd.read_parquet(output) if output.exists() else None
    if done is not None:
        call_ids = call_ids.loc[~call_ids.isin(done["call_id"])]
    ids = call_ids.tolist()
    if persist:
        result = embed_all.remote(ids, source["dataset"], source["revision"], docs_per_task)
        print(json.dumps(result, indent=2), flush=True)
        return
    prepared = prepare_docs.remote(ids, source["dataset"], source["revision"])
    if prepared != len(ids):
        raise RuntimeError(f"Remote text rebuild matched {prepared} of {len(ids)} call IDs")
    tasks = [ids[i : i + docs_per_task] for i in range(0, len(ids), docs_per_task)]
    print(f"Embedding {len(ids)} documents in {len(tasks)} tasks on {device}", flush=True)
    worker = FinBert
    if device == "gpu":
        worker = FinBert.with_options(gpu="A10G", cpu=4.0, memory=16384, max_containers=6)
    started = time.time()
    records: list[dict] = []
    for i, batch in enumerate(worker().embed.map(tasks, order_outputs=False)):
        records.extend(batch)
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(tasks)} tasks, {time.time() - started:.0f}s", flush=True)

    frame = pd.DataFrame(records)
    embedding = np.vstack(frame.pop("embedding").to_numpy()).astype(np.float32)
    emb = pd.DataFrame(embedding, columns=[f"emb_{i:03d}" for i in range(embedding.shape[1])])
    frame = pd.concat([frame.reset_index(drop=True), emb], axis=1)
    if done is not None:
        frame = pd.concat([done, frame], ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    meta = {
        "model": MODEL_NAME,
        "revision": frame["model_revision"].dropna().unique().tolist(),
        "window_tokens": WINDOW_TOKENS,
        "max_windows": MAX_WINDOWS,
        "documents": len(frame),
        "seconds": round(time.time() - started, 1),
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
