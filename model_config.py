"""Shared TinyBERT identity for training, the dashboard, and the latency benchmark.

The default revision is the commit resolved by the published run. A later
Hugging Face default cannot replace it. Set TINYBERT_REVISION to override.
"""
import os

MODEL_ID = "prajjwal1/bert-tiny"
PINNED_REVISION = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
LAST_RESOLVED_REVISION = None


def model_revision():
    """Revision passed to from_pretrained. Env override, otherwise the pinned commit."""
    value = os.environ.get("TINYBERT_REVISION", "").strip()
    return value or PINNED_REVISION


def pretrained_kwargs():
    """Keyword arguments for from_pretrained. Always includes a revision."""
    return {"revision": model_revision()}


def _snapshot_commit(repo_id, filename, revision):
    """Commit folder of a cached Hub file. Tokenizers often omit _commit_hash."""
    try:
        from transformers.utils import cached_file
    except ImportError:
        return None
    try:
        path = cached_file(repo_id, filename, revision=revision, local_files_only=True)
    except (OSError, ValueError, EnvironmentError):
        return None
    if not path:
        return None
    parts = os.path.normpath(str(path)).split(os.sep)
    if "snapshots" not in parts:
        return None
    index = parts.index("snapshots")
    if index + 1 >= len(parts):
        return None
    return parts[index + 1]


def _commit_hash(loaded):
    commit = getattr(loaded, "_commit_hash", None)
    config = getattr(loaded, "config", None)
    if commit is None and config is not None:
        commit = getattr(config, "_commit_hash", None)
    if commit:
        return commit
    repo_id = getattr(loaded, "name_or_path", None)
    if not repo_id:
        return None
    for filename in ("tokenizer.json", "vocab.txt", "config.json", "model.safetensors", "pytorch_model.bin"):
        snapshot = _snapshot_commit(repo_id, filename, model_revision())
        if snapshot:
            return snapshot
    return None


def _is_commit_sha(value):
    text = str(value).strip().lower()
    return len(text) == 40 and all(char in "0123456789abcdef" for char in text)


def remember_revision(tokenizer, model):
    """Record the shared commit. Reject a tokenizer/model mismatch or a different SHA than requested."""
    global LAST_RESOLVED_REVISION
    tokenizer_commit = _commit_hash(tokenizer)
    model_commit = _commit_hash(model)
    if not tokenizer_commit or not model_commit:
        raise RuntimeError(
            "TinyBERT load did not record a commit hash on both the tokenizer and the model."
        )
    if str(tokenizer_commit).lower() != str(model_commit).lower():
        raise RuntimeError(
            f"TinyBERT tokenizer revision {tokenizer_commit} does not match model revision {model_commit}."
        )
    requested = model_revision()
    if _is_commit_sha(requested) and requested.lower() != str(tokenizer_commit).lower():
        raise RuntimeError(
            f"Resolved TinyBERT revision {tokenizer_commit} does not match the requested revision {requested}."
        )
    LAST_RESOLVED_REVISION = str(tokenizer_commit)
    return LAST_RESOLVED_REVISION


def load_tinybert():
    """Load the pinned tokenizer and model, and require both to resolve to the same commit."""
    from transformers import AutoModel, AutoTokenizer

    kwargs = pretrained_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kwargs)
    model = AutoModel.from_pretrained(MODEL_ID, **kwargs)
    remember_revision(tokenizer, model)
    model.eval()
    return tokenizer, model
