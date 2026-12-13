"""Shared TinyBERT identity for training, the dashboard, and the latency benchmark.

The default revision is the commit resolved by the published run. A later
Hugging Face default cannot replace it. Set TINYBERT_REVISION to override.
"""
import hashlib
import json
import os

BUNDLE_FILES = (
    ("pca_adapter", "pca_adapter.joblib"),
    ("ebm_model", "ebm_model.joblib"),
    ("feature_names", "ebm_feature_names.json"),
    ("default_row", "ebm_default_row.json"),
)
MANIFEST_NAME = "tinybert_revision.json"

MODEL_ID = "prajjwal1/bert-tiny"
PINNED_REVISION = "6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837"
LAST_RESOLVED_REVISION = None


def model_revision():
    """Revision passed to from_pretrained. Env override, otherwise the pinned commit."""
    value = os.environ.get("TINYBERT_REVISION", "").strip()
    return value or PINNED_REVISION


def pretrained_kwargs(revision=None):
    """Keyword arguments for from_pretrained. An explicit revision wins over the environment."""
    chosen = str(revision).strip() if revision else model_revision()
    return {"revision": chosen}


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


def _commit_hash(loaded, revision=None):
    commit = getattr(loaded, "_commit_hash", None)
    config = getattr(loaded, "config", None)
    if commit is None and config is not None:
        commit = getattr(config, "_commit_hash", None)
    if commit:
        return commit
    repo_id = getattr(loaded, "name_or_path", None)
    if not repo_id:
        return None
    requested = str(revision).strip() if revision else model_revision()
    for filename in ("tokenizer.json", "vocab.txt", "config.json", "model.safetensors", "pytorch_model.bin"):
        snapshot = _snapshot_commit(repo_id, filename, requested)
        if snapshot:
            return snapshot
    return None


def _is_commit_sha(value):
    text = str(value).strip().lower()
    return len(text) == 40 and all(char in "0123456789abcdef" for char in text)


def remember_revision(tokenizer, model, requested=None):
    """Record the shared commit. Reject a tokenizer/model mismatch or a different SHA than requested."""
    global LAST_RESOLVED_REVISION
    requested = str(requested).strip() if requested else model_revision()
    tokenizer_commit = _commit_hash(tokenizer, requested)
    model_commit = _commit_hash(model, requested)
    if not tokenizer_commit or not model_commit:
        raise RuntimeError(
            "TinyBERT load did not record a commit hash on both the tokenizer and the model."
        )
    if str(tokenizer_commit).lower() != str(model_commit).lower():
        raise RuntimeError(
            f"TinyBERT tokenizer revision {tokenizer_commit} does not match model revision {model_commit}."
        )
    if _is_commit_sha(requested) and requested.lower() != str(tokenizer_commit).lower():
        raise RuntimeError(
            f"Resolved TinyBERT revision {tokenizer_commit} does not match the requested revision {requested}."
        )
    LAST_RESOLVED_REVISION = str(tokenizer_commit)
    return LAST_RESOLVED_REVISION


def load_tinybert(revision=None):
    """Load tokenizer and model at `revision`.

    An explicit revision is the one passed to from_pretrained. It is not read again
    from TINYBERT_REVISION, so a Streamlit cache key and the loaded snapshot stay the same.
    This does not check the saved PCA/EBM.
    """
    from transformers import AutoModel, AutoTokenizer

    chosen = str(revision).strip() if revision else model_revision()
    kwargs = pretrained_kwargs(revision=chosen)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **kwargs)
    model = AutoModel.from_pretrained(MODEL_ID, **kwargs)
    remember_revision(tokenizer, model, requested=chosen)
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


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_artifact_bundle(viz_dir, tinybert_revision):
    """Write the manifest only after PCA, EBM, feature names, and the default row are on disk.

    The PCA file is written earlier. This manifest is the record that those four files
    belong to one finished run. A crash between the PCA save and the EBM save leaves
    the previous manifest in place, so the new PCA no longer matches it.
    """
    if tinybert_revision is None or str(tinybert_revision).strip() == "":
        raise RuntimeError("Cannot publish the artifact bundle without a resolved TinyBERT commit.")
    hashes = {}
    for key, name in BUNDLE_FILES:
        path = os.path.join(viz_dir, name)
        if not os.path.isfile(path):
            raise RuntimeError(
                f"Cannot publish the artifact bundle. {name} is missing, so PCA and EBM are not a complete run."
            )
        hashes[key] = _sha256_file(path)
    revision = str(tinybert_revision).strip()
    bundle_id = compute_artifact_bundle_id(hashes, revision)
    manifest = {
        "artifact_bundle_id": bundle_id,
        "tinybert_model_id": MODEL_ID,
        "tinybert_revision_resolved": revision,
        "sha256": hashes,
    }
    final_path = os.path.join(viz_dir, MANIFEST_NAME)
    temporary_path = final_path + ".tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, final_path)
    except Exception:
        if os.path.isfile(temporary_path):
            os.remove(temporary_path)
        raise
    return manifest


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{os.path.basename(path)} is not valid JSON.") from exc


def compute_artifact_bundle_id(hashes, tinybert_revision):
    """Identifier of one sealed run: the four file hashes plus the TinyBERT commit."""
    material = json.dumps(
        {"sha256": hashes, "tinybert_revision_resolved": str(tinybert_revision).strip()},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def load_published_bundle(viz_dir):
    path = os.path.join(viz_dir, MANIFEST_NAME)
    if not os.path.isfile(path):
        return None
    payload = _read_json(path)
    if not isinstance(payload, dict):
        return None
    return payload


def verify_artifact_bundle(viz_dir):
    """Refuse the set unless the four files still match the manifest published at the end of the run."""
    manifest = load_published_bundle(viz_dir)
    if not manifest or not manifest.get("artifact_bundle_id") or not isinstance(manifest.get("sha256"), dict):
        raise RuntimeError(
            "The artifact manifest is not a sealed PCA and EBM bundle. "
            "It is published only after the PCA, the EBM, the feature names, and the default row are all saved."
        )
    recorded = manifest["sha256"]
    hashes = {}
    for key, name in BUNDLE_FILES:
        path = os.path.join(viz_dir, name)
        if not os.path.isfile(path):
            raise RuntimeError(f"{name} is missing from the artifact bundle.")
        digest = _sha256_file(path)
        hashes[key] = digest
        if digest != recorded.get(key):
            raise RuntimeError(
                f"{name} does not match artifact bundle {manifest['artifact_bundle_id']}. "
                "The PCA and the EBM are not from the same completed run."
            )
    revision = str(manifest.get("tinybert_revision_resolved") or "").strip()
    if not revision:
        raise RuntimeError("The artifact manifest does not record the TinyBERT revision used to seal the bundle.")
    expected_id = compute_artifact_bundle_id(hashes, revision)
    if manifest.get("artifact_bundle_id") != expected_id:
        raise RuntimeError(
            "artifact_bundle_id does not match the file hashes and TinyBERT revision in the manifest."
        )
    metadata_path = os.path.join(viz_dir, "run_metadata.json")
    if os.path.isfile(metadata_path):
        metadata = _read_json(metadata_path)
        if isinstance(metadata, dict):
            meta_revision = metadata.get("tinybert_revision_resolved")
            manifest_revision = manifest.get("tinybert_revision_resolved")
            if meta_revision and str(meta_revision).lower() != str(manifest_revision).lower():
                raise RuntimeError(
                    "run_metadata.json records a different TinyBERT revision than the sealed artifact bundle."
                )
            meta_id = metadata.get("artifact_bundle_id")
            if meta_id and meta_id != manifest["artifact_bundle_id"]:
                raise RuntimeError(
                    "run_metadata.json records a different artifact_bundle_id than the sealed manifest."
                )
    return manifest


def read_artifact_revision(viz_dir):
    """TinyBERT commit sealed with the PCA and EBM, after the file hashes match."""
    return verify_artifact_bundle(viz_dir)["tinybert_revision_resolved"]
