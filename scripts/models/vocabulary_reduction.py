"""Run isolated validation trials for minimum training-tag document frequency."""

import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import load_npz, save_npz

from scripts.common.evaluate import evaluate
from scripts.common.features import ROOT, load_interactions, load_track_features
from scripts.common.scoring import export_predictions
from scripts.models import als, baselines
from scripts.models.hyperparameter_search import _key, _peak_mib, _worker, _write_json

# The executed selection in notebook 07, including its experimental LSQR cap.
SELECTED_ALS = {
    "factors": 128, "regularization": 0.1, "confidence_scale": 10.0, "iterations": 5,
    "random_seed": 42, "num_threads": 0,
}
SELECTED_PENALTY = 1.0
SELECTED_SOLVER = {"atol": 1e-6, "btol": 1e-6, "iter_lim": 1000}


def prepare_experiment(root: Path = ROOT) -> tuple[Path, Path, dict[str, str]]:
    """Reuse the selected, verified ALS factors and cache the aligned interactions once."""
    models = root / "data/models"
    experiment = models / "vocabulary_reduction"
    training_path = "data/splits/train_interactions.parquet"
    files = [
        training_path, "data/splits/split_config.json", "data/splits/track_splits.parquet",
        "data/splits/eligible_users.parquet", "data/splits/ground_truth.parquet",
        "data/processed/tracks.parquet", "validation/data_reference.json", "uv.lock",
        "scripts/common/features.py", "scripts/common/evaluate.py", "scripts/common/scoring.py",
        "scripts/models/als.py", "scripts/models/baselines.py", "scripts/models/ridge.py",
        "scripts/models/hyperparameter_search.py",
    ]
    inputs = {path: als.artifact_sha256(root / path) for path in files}
    existing = models / "hyperparameter_search"
    model_dir = None
    for manifest in sorted(existing.glob("*/features.json")):
        previous = json.loads(manifest.read_text())["inputs"]
        if any(previous.get(path) != inputs[path] for path in (
            training_path, "data/splits/track_splits.parquet", "data/splits/eligible_users.parquet",
        )):
            continue
        for path in sorted(manifest.parent.glob("als/*/data/models/als_config.json")):
            config = json.loads(path.read_text())
            if all(config[name] == value for name, value in SELECTED_ALS.items()):
                model_dir = path.parent
                break
        if model_dir is not None:
            break

    if model_dir is None:
        run = experiment / "als" / _key({
            "settings": SELECTED_ALS,
            "inputs": {name: inputs[name] for name in (
                training_path, "data/splits/track_splits.parquet", "data/splits/eligible_users.parquet",
                "scripts/models/als.py", "uv.lock",
            )},
        })
        model_dir = run / "data/models"
        if not (run / "cost.json").is_file():
            _worker("als", root, run, SELECTED_ALS)

    config, hashes = als.verify_als_export(model_dir)
    if any(config[name] != value for name, value in SELECTED_ALS.items()):
        raise ValueError("The ALS factors do not match the notebook 07 selection.")
    cache = experiment / _key({"inputs": inputs, "als": hashes, "solver": SELECTED_SOLVER})
    cache.mkdir(parents=True, exist_ok=True)
    metadata_path = cache / "interactions.json"
    matrix_path = cache / "interactions.npz"
    if not metadata_path.is_file():
        matrix, users, train_ids = load_interactions(root)
        save_npz(matrix_path, matrix, compressed=False)
        _write_json(metadata_path, {
            "users": users, "train_tracks": train_ids, "sha256": als.artifact_sha256(matrix_path),
        })
    metadata = json.loads(metadata_path.read_text())
    if als.artifact_sha256(matrix_path) != metadata["sha256"]:
        raise ValueError("Cached MinDF interactions failed SHA-256 verification.")
    return cache, model_dir, hashes


def _build_features(root: Path, run: Path, min_df: int) -> None:
    alignment = json.loads((run.parent / "interactions.json").read_text())
    start = perf_counter()
    matrices, ids, vocabulary = load_track_features(
        "tfidf", root, training_ids=alignment["train_tracks"], min_df=min_df,
    )
    seconds = perf_counter() - start
    train, validation = matrices["train"], matrices["validation"]
    usable = np.flatnonzero(np.diff(train.indptr))
    if not len(usable):
        raise ValueError(f"No tagged training tracks survived min_df={min_df}.")
    stats = {}
    for split, matrix in (("train", train), ("validation", validation)):
        stats[split] = {
            "rows": matrix.shape[0], "nnz": matrix.nnz, "zero": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
            "mib": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20,
        }
    if min_df == 1:
        counts = np.bincount(train.indices, minlength=train.shape[1])
        df, tags = np.unique(counts, return_counts=True)
        _write_json(run / "frequency.json", {"df": df.tolist(), "tags": tags.tolist()})
    for name, matrix in (("full_train", train), ("train", train[usable]), ("validation", validation)):
        save_npz(run / f"{name}.npz", matrix)
    _write_json(run / "features.json", {
        **{key: alignment[key] for key in ("users", "train_tracks")},
        "validation_tracks": ids["validation"], "validation_tag_counts": np.diff(validation.indptr).tolist(),
        "usable_rows": usable.tolist(), "vocabulary_size": len(vocabulary), "stats": stats,
        "feature_seconds": seconds, "feature_peak_mib": _peak_mib(),
    })


def _tag_profile(root: Path, run: Path) -> None:
    info = json.loads((run / "features.json").read_text())
    interactions = load_npz(run.parent / "interactions.npz")
    train, validation = load_npz(run / "full_train.npz"), load_npz(run / "validation.npz")
    if interactions.shape != (len(info["users"]), len(info["train_tracks"])) or interactions.shape[1] != train.shape[0]:
        raise ValueError("Tag-profile interaction columns must align with training feature rows.")
    start = perf_counter()
    ranks, scores, profile = baselines._tag_rankings(
        interactions, train, validation, baselines.TOP_K, baselines.USER_BATCH_SIZE,
    )
    seconds = perf_counter() - start
    predictions = run / "tag_profile.parquet"
    export_predictions(predictions, info["validation_tracks"], info["users"], ranks, scores)
    total, zero, metrics = evaluate(predictions, "validation", root / "data/splits")
    if total != len(info["validation_tracks"]) or total == zero:
        raise ValueError("Tag-profile validation coverage is incomplete.")
    profile["zero_profiles"] = int(profile["zero_profiles"])
    profile["zero_feature_tracks"] = int(profile["zero_feature_tracks"])
    _write_json(run / "tag_profile.json", {
        "metrics": metrics, "profile": profile, "inference_seconds": seconds - profile["profile_seconds"],
        "peak_mib": _peak_mib(), "prediction_sha256": als.artifact_sha256(predictions),
    })


def fit_ridge(
    features: Path, model_dir: Path, hashes: dict[str, str], penalty: float, root: Path = ROOT,
) -> dict:
    """Refit Ridge for one cached MinDF vocabulary and penalty, then score validation."""
    run = features / f"ridge-{penalty:g}"
    if not (run / "result.json").is_file():
        _worker("ridge", root, run, {
            "cache": str(features), "model_dir": str(model_dir), "als_hashes": hashes,
            "ridge_lambda": penalty, "solver": SELECTED_SOLVER,
        })
    result = json.loads((run / "result.json").read_text())
    for name, digest in result.get("artifact_sha256", {}).items():
        if als.artifact_sha256(run / name) != digest:
            raise ValueError(f"Cached Ridge artifact {name} failed SHA-256 verification.")
    if "metrics" in result:
        result["ridge_model_mib"] = np.load(run / "ridge_weights.npy", mmap_mode="r").nbytes / 2**20
    return {**result, "predictions": run / "validation.parquet"}


def run_threshold(
    cache: Path, model_dir: Path, hashes: dict[str, str], min_df: int, root: Path = ROOT,
) -> dict:
    """Build the threshold's features and evaluate both models with the selected penalty."""
    run = cache / f"min-df-{min_df}"
    run.mkdir(exist_ok=True)
    for step, filename in (("features", "features.json"), ("tag-profile", "tag_profile.json")):
        if not (run / filename).is_file():
            subprocess.run(
                [sys.executable, "-m", "scripts.models.vocabulary_reduction", step, str(root), str(run), str(min_df)],
                cwd=root, check=True,
            )
    info = json.loads((run / "features.json").read_text())
    profile = json.loads((run / "tag_profile.json").read_text())
    if als.artifact_sha256(run / "tag_profile.parquet") != profile["prediction_sha256"]:
        raise ValueError("Cached Tag-profile predictions failed SHA-256 verification.")
    ridge = fit_ridge(run, model_dir, hashes, SELECTED_PENALTY, root)
    return {
        "min_df": min_df, "features": run,
        **{name: info[name] for name in (
            "vocabulary_size", "stats", "feature_seconds", "feature_peak_mib",
            "validation_tracks", "validation_tag_counts",
        )},
        "ridge": ridge, "tag_profile": {**profile, "predictions": run / "tag_profile.parquet"},
    }


if __name__ == "__main__":
    step, root, run, min_df = sys.argv[1:]
    if step == "features":
        _build_features(Path(root), Path(run), int(min_df))
    elif step == "tag-profile":
        _tag_profile(Path(root), Path(run))
    else:
        raise ValueError(f"Unknown experiment step {step}")
