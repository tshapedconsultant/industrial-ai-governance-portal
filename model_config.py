"""Shared TinyBERT identity for training, the dashboard, and the latency benchmark."""
import os

MODEL_ID = "prajjwal1/bert-tiny"
LAST_RESOLVED_REVISION = None


def model_revision():
    """Revision requested by TINYBERT_REVISION, or None when the snapshot is not pinned."""
    value = os.environ.get("TINYBERT_REVISION", "").strip()
    return value or None


def pretrained_kwargs():
    """Keyword arguments for from_pretrained. Empty when no revision is pinned."""
    revision = model_revision()
    if revision:
        return {"revision": revision}
    return {}


def remember_revision(loaded):
    """Store the commit hash transformers recorded on a loaded tokenizer or model."""
    global LAST_RESOLVED_REVISION
    commit = getattr(loaded, "_commit_hash", None)
    config = getattr(loaded, "config", None)
    if commit is None and config is not None:
        commit = getattr(config, "_commit_hash", None)
    if commit:
        LAST_RESOLVED_REVISION = commit
    return commit
