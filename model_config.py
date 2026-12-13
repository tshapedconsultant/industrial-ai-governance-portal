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
    """Load the requested tokenizer and model, and require both to resolve to the same commit.

    This does not check the saved PCA/EBM. Call require_artifact_revision after this
    load before scoring with those artifacts. A TINYBERT_REVISION override can be
    internally consistent and still sit in a different embedding space.
    """
    from transformers import AutoModel, AutoTokenizer

    kwargs = pretrained_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kwargs)
    model = AutoModel.from_pretrained(MODEL_ID, **kwargs)
    remember_revision(tokenizer, model)
    model.eval()
    return tokenizer, model


def require_artifact_revision(resolved, artifact_revision):
    """Refuse a load whose commit is not the one that fit the saved PCA and EBM."""
    if artifact_revision is None or str(artifact_revision).strip() == "":
        raise RuntimeError(
            "The saved PCA/EBM artifacts do not record a TinyBERT revision. "
            "Re-run the pipeline so the revision is stored with the PCA."
        )
    expected = str(artifact_revision).strip()
    actual = str(resolved).strip()
    if actual.lower() != expected.lower():
        raise RuntimeError(
            f"Loaded TinyBERT revision {actual} does not match {expected}, "
            "the revision used to fit the saved PCA and EBM. "
            "Tokenizer and model can still agree with each other when TINYBERT_REVISION "
            "points at a different snapshot. Unset TINYBERT_REVISION or set it to that commit."
        )
    return expected


def read_artifact_revision(viz_dir):
    """Revision recorded with the PCA. Sidecar and run_metadata.json must agree when both exist."""
    sidecar_path = os.path.join(viz_dir, "tinybert_revision.json")
    metadata_path = os.path.join(viz_dir, "run_metadata.json")
    sidecar = _revision_field(sidecar_path)
    recorded = _revision_field(metadata_path)
    if sidecar and recorded and sidecar.lower() != recorded.lower():
        raise RuntimeError(
            f"tinybert_revision.json records {sidecar} but run_metadata.json records {recorded}. "
            "The PCA revision and the run metadata disagree."
        )
    return sidecar or recorded


def _revision_field(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        payload = json_load(handle)
    if not isinstance(payload, dict):
        return None
    value = payload.get("tinybert_revision_resolved")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def json_load(handle):
    import json
    return json.load(handle)
