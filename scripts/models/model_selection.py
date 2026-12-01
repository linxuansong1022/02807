"""Run and cache validation-only ALS, Ridge, and tag-profile comparisons."""

from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import duckdb
import numpy as np
from scipy.sparse import load_npz, save_npz

from scripts.common.evaluate import RANK_CUTOFFS, evaluate
from scripts.common.features import ROOT, load_interactions, load_track_features
from scripts.common.scoring import export_predictions
from scripts.models import als, baselines, ridge

SOLVER = {"atol": ridge.DEFAULTS["atol"], "btol": ridge.DEFAULTS["btol"], "iter_lim": 1000}
TRACK_BATCH_SIZE = 64
FEATURE_FILES = ("full_train.npz", "train.npz", "validation.npz")
INPUTS = (
    "data/processed/tracks.parquet", "data/splits/eligible_users.parquet", "data/splits/track_splits.parquet",
    "data/splits/train_interactions.parquet", "data/splits/ground_truth.parquet",
    "data/splits/split_config.json", "validation/data_reference.json", "uv.lock",
    "scripts/common/features.py", "scripts/common/scoring.py", "scripts/common/evaluate.py",
    "scripts/models/als.py", "scripts/models/ridge.py", "scripts/models/baselines.py",
    "scripts/models/model_selection.py",
)


def _key(settings: dict) -> str:
    return sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]


def _write(path: Path, data: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        temporary = Path(file.name)
    temporary.replace(path)


def _verify(directory: Path, hashes: dict) -> None:
    for name, digest in hashes.items():
        if als.artifact_sha256(directory / name) != digest:
            raise ValueError(f"Cached {directory / name} failed SHA-256 verification.")


def _peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def prepare_cache(root: Path = ROOT) -> Path:
    """Open the isolated cache for the current inputs and implementations."""
    cache = root / "data/models/model_selection" / _key({name: als.artifact_sha256(root / name) for name in INPUTS})
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _worker(kind: str, root: Path, run: Path, options: dict) -> None:
    run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "scripts.models.model_selection", kind, str(root), str(run), json.dumps(options)],
        cwd=root, check=True,
    )


def _train_als(root: Path, run: Path, options: dict) -> None:
    (run / "data").mkdir(exist_ok=True)
    for source, link in ((root / "data/splits", run / "data/splits"), (root / "validation", run / "validation")):
        if not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"Incorrect training input link at {link}.")
    if (run / "data/models").is_symlink():
        raise ValueError("ALS outputs must be local to the experiment run.")
    als.train_als(root=run, show_progress=False, **options)
    _write(run / "cost.json", {"als_peak_mib": _peak_mib()})


def _build_features(root: Path, run: Path, options: dict) -> None:
    start = perf_counter()
    matrices, ids, vocabulary = load_track_features("tfidf", root, min_df=options["min_df"])
    seconds = perf_counter() - start
    with duckdb.connect() as db:
        users = [user for (user,) in db.execute(
            "SELECT user_id FROM read_parquet(?) ORDER BY user_id", [str(root / "data/splits/eligible_users.parquet")],
        ).fetchall()]
    train, validation = matrices["train"], matrices["validation"]
    usable = np.flatnonzero(np.diff(train.indptr))
    if not len(usable):
        raise ValueError("No training tracks retained tag features.")
    stats = {}
    for split, matrix in (("train", train), ("validation", validation)):
        stats[split] = {
            "rows": matrix.shape[0], "nnz": matrix.nnz, "zero": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
            "mib": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20,
        }
    counts = np.bincount(train.indices, minlength=train.shape[1])
    df, tags = np.unique(counts, return_counts=True)
    for name, matrix in zip(FEATURE_FILES, (train, train[usable], validation), strict=True):
        save_npz(run / name, matrix)
    _write(run / "features.json", {
        "users": users, "train_tracks": ids["train"], "validation_tracks": ids["validation"],
        "usable_rows": usable.tolist(), "validation_tag_counts": np.diff(validation.indptr).tolist(),
        "vocabulary_size": len(vocabulary), "stats": stats, "frequency": {"df": df.tolist(), "tags": tags.tolist()},
        "feature_seconds": seconds, "feature_peak_mib": _peak_mib(),
        "array_hashes": {name: als.artifact_sha256(run / name) for name in FEATURE_FILES},
    })


def prepare_features(cache: Path, min_df: int, root: Path = ROOT) -> tuple[Path, dict]:
    """Reuse a fingerprinted training and validation feature cache for both methods."""
    run = cache / f"min-df-{min_df}"
    path = run / "features.json"
    if not path.is_file():
        _worker("features", root, run, {"min_df": min_df})
    info = json.loads(path.read_text())
    if set(info["array_hashes"]) != set(FEATURE_FILES):
        raise ValueError("The feature cache is missing an array fingerprint.")
    _verify(run, info["array_hashes"])
    return run, info


def _build_interactions(root: Path, run: Path, _options: dict) -> None:
    matrix, users, tracks = load_interactions(root)
    path = run / "interactions.npz"
    save_npz(path, matrix, compressed=False)
    _write(run / "interactions.json", {
        "users": users, "train_tracks": tracks, "sha256": als.artifact_sha256(path),
    })


def prepare_interactions(cache: Path, root: Path = ROOT) -> None:
    """Cache the aligned play counts once for the Tag-profile trials."""
    manifest = cache / "interactions.json"
    if not manifest.is_file():
        _worker("interactions", root, cache, {})
    _verify(cache, {"interactions.npz": json.loads(manifest.read_text())["sha256"]})


def _evaluate(root: Path, run: Path, info: dict, ranks: np.ndarray, scores: np.ndarray) -> dict:
    predictions = run / "validation.parquet"
    export_predictions(predictions, info["validation_tracks"], info["users"], ranks, scores)
    total, zero, metrics = evaluate(predictions, "validation", root / "data/splits")
    if total != len(info["validation_tracks"]) or total == zero:
        raise ValueError("Validation prediction coverage or ground truth is incomplete.")
    return {"metrics": metrics, "validation_tracks": total, "zero_listener_tracks": zero}


def _fit_ridge(root: Path, run: Path, options: dict) -> None:
    features, model_dir = Path(options["features"]), Path(options["model_dir"])
    info = json.loads((features / "features.json").read_text())
    config, hashes = als.verify_als_export(model_dir)
    if hashes != options["als_sha256"]:
        raise ValueError("ALS artifacts changed before the Ridge trial.")
    dimension = config["factors"]
    users, user_factors = ridge.read_factors(model_dir / als.ALS_FILES[1], "user_id", dimension)
    tracks, track_factors = ridge.read_factors(model_dir / als.ALS_FILES[2], "track_id", dimension)
    if users != info["users"] or tracks != info["train_tracks"]:
        raise ValueError("ALS factor IDs do not align with the verified training split.")
    train, validation = (load_npz(features / name) for name in FEATURE_FILES[1:])
    targets = track_factors[info["usable_rows"]]
    start = perf_counter()
    try:
        weights, diagnostics = ridge.fit_weights(train, targets, regularization=options["penalty"], **options["solver"])
    except RuntimeError as error:
        _write(run / "result.json", {
            "error": str(error), "ridge_seconds": perf_counter() - start, "ridge_peak_mib": _peak_mib(),
        })
        return
    fit_seconds = perf_counter() - start
    rmse = float(np.sqrt(np.mean(np.square(train @ weights - targets, dtype=np.float64))))
    start = perf_counter()
    embeddings = validation @ weights
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite validation embeddings.")
    ranks, scores, _ = ridge.rank_tracks(user_factors, embeddings, RANK_CUTOFFS[-1], TRACK_BATCH_SIZE)
    inference_seconds = perf_counter() - start
    report = _evaluate(root, run, info, ranks, scores)
    np.save(run / "ridge_weights.npy", weights, allow_pickle=False)
    _write(run / "result.json", {
        **report, "training_rmse": rmse, "weight_norm": float(np.linalg.norm(weights)),
        "ridge_seconds": fit_seconds, "inference_seconds": inference_seconds, "ridge_peak_mib": _peak_mib(),
        "model_mib": (user_factors.nbytes + track_factors.nbytes + weights.nbytes) / 2**20,
        "ridge_model_mib": weights.nbytes / 2**20, "lsqr": diagnostics,
        "artifact_sha256": {name: als.artifact_sha256(run / name) for name in ("validation.parquet", "ridge_weights.npy")},
    })


def _tag_profile(root: Path, run: Path, options: dict) -> None:
    features = Path(options["features"])
    info = json.loads((features / "features.json").read_text())
    alignment = json.loads((features.parent / "interactions.json").read_text())
    interactions = load_npz(features.parent / "interactions.npz")
    if any(alignment[key] != info[key] for key in ("users", "train_tracks")):
        raise ValueError("Tag-profile interaction IDs do not align with the feature cache.")
    train, validation = (load_npz(features / name) for name in (FEATURE_FILES[0], FEATURE_FILES[2]))
    if interactions.shape != (len(info["users"]), train.shape[0]):
        raise ValueError("Tag-profile interaction shape differs from the aligned IDs.")
    start = perf_counter()
    ranks, scores, profile = baselines.tag_rankings(
        interactions, train, validation, baselines.TOP_K, baselines.USER_BATCH_SIZE,
    )
    inference = perf_counter() - start - profile["profile_seconds"]
    report = _evaluate(root, run, info, ranks, scores)
    profile = {key: int(value) if isinstance(value, np.integer) else value for key, value in profile.items()}
    _write(run / "result.json", {
        **report, "profile": profile, "inference_seconds": inference, "peak_mib": _peak_mib(),
        "artifact_sha256": {"validation.parquet": als.artifact_sha256(run / "validation.parquet")},
    })


def _result(kind: str, root: Path, run: Path, options: dict) -> dict:
    path = run / "result.json"
    if not path.is_file():
        _worker(kind, root, run, options)
    report = json.loads(path.read_text())
    if "metrics" in report:
        expected = {"validation.parquet", "ridge_weights.npy"} if kind == "ridge" else {"validation.parquet"}
        if set(report["artifact_sha256"]) != expected:
            raise ValueError("The trial result is missing an artifact fingerprint.")
        _verify(run, report["artifact_sha256"])
    return {**report, "predictions": str(run / "validation.parquet")}


def _ridge_run(features: Path, study: str, hashes: dict, penalty: float, solver: dict) -> Path:
    return features / study / _key({
        "als_sha256": hashes, "ridge_lambda": float(penalty), "solver": solver, "track_batch_size": TRACK_BATCH_SIZE,
    })


def run_ridge(
    features: Path, parameters: dict, penalty: float, *, solver: dict = SOLVER,
    study: str = "sensitivity", root: Path = ROOT,
) -> dict:
    """Evaluate an aligned Ridge fit with verified, reused or newly trained ALS factors."""
    if study not in ("sensitivity", "vocabulary"):
        raise ValueError("Choose the sensitivity or vocabulary study.")
    als_run = features.parent / "als" / _key(parameters)
    if parameters == als.DEFAULTS:
        model_dir, peak = root / "data/models", None
    else:
        if not (als_run / "cost.json").is_file():
            _worker("als", root, als_run, parameters)
        model_dir = als_run / "data/models"
        peak = json.loads((als_run / "cost.json").read_text())["als_peak_mib"]
    config, hashes = als.verify_als_export(model_dir)
    if {name: config[name] for name in als.DEFAULTS} != parameters:
        raise ValueError("Cached ALS settings differ from the requested trial.")
    result = _result("ridge", root, _ridge_run(features, study, hashes, penalty, solver), {
        "features": str(features), "model_dir": str(model_dir), "als_sha256": hashes,
        "penalty": penalty, "solver": solver,
    })
    return {
        **result, "als": parameters, "ridge_lambda": penalty, "solver": solver, "als_sha256": hashes,
        "als_seconds": config["training_seconds"], "als_peak_mib": peak,
    }


def run_tag_profile(features: Path, root: Path = ROOT) -> dict:
    """Evaluate the existing Tag-profile method for one training vocabulary."""
    return _result("tag-profile", root, features / "tag-profile", {"features": str(features)})


def save_selection(cache: Path, trial: dict) -> dict:
    """Record the selected full-vocabulary fit for subsequent MinDF comparisons."""
    selection = {key: trial[key] for key in ("als", "als_sha256", "ridge_lambda", "solver", "metrics")}
    _write(cache / "selection.json", selection)
    return selection


if __name__ == "__main__":
    kind, root, run, options = sys.argv[1:]
    workers = {
        "als": _train_als, "features": _build_features, "interactions": _build_interactions,
        "ridge": _fit_ridge, "tag-profile": _tag_profile,
    }
    workers[kind](Path(root), Path(run), json.loads(options))
