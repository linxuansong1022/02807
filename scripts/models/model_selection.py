"""Run validation-only comparisons in subprocesses to measure peak memory."""

import json
from pathlib import Path
import resource
import subprocess
import sys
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


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _peak_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 2**10)


def _worker(kind: str, root: Path, run: Path, options: dict) -> None:
    run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "scripts.models.model_selection", kind, str(root), str(run), json.dumps(options)],
        cwd=root, check=True,
    )


def _train_als(root: Path, run: Path, options: dict) -> None:
    als.train_als(root=root, output=run, show_progress=False, **options)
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
    })


def prepare_features(cache: Path, min_df: int, root: Path = ROOT) -> tuple[Path, dict]:
    """Prepare each threshold once in this experiment run."""
    run = cache / f"min-df-{min_df}"
    path = run / "features.json"
    if not path.is_file():
        _worker("features", root, run, {"min_df": min_df})
    return run, json.loads(path.read_text())


def _build_interactions(root: Path, run: Path, _options: dict) -> None:
    matrix, users, tracks = load_interactions(root)
    path = run / "interactions.npz"
    save_npz(path, matrix, compressed=False)
    _write(run / "interactions.json", {
        "users": users, "train_tracks": tracks,
    })


def prepare_interactions(cache: Path, root: Path = ROOT) -> None:
    """Prepare the aligned play counts once for the Tag-profile trials."""
    manifest = cache / "interactions.json"
    if not manifest.is_file():
        _worker("interactions", root, cache, {})


def _evaluate(root: Path, run: Path, info: dict, ranks: np.ndarray, scores: np.ndarray) -> dict:
    predictions = run / "validation.parquet"
    export_predictions(predictions, info["validation_tracks"], info["users"], ranks, scores)
    total, zero, metrics = evaluate(predictions, "validation", root / "data/splits")
    if total == zero:
        raise ValueError("Validation needs tracks with observed listeners.")
    return {"metrics": metrics, "validation_tracks": total, "zero_listener_tracks": zero}


def _fit_ridge(root: Path, run: Path, options: dict) -> None:
    features, model_dir = Path(options["features"]), Path(options["model_dir"])
    info = json.loads((features / "features.json").read_text())
    dimension = json.loads((model_dir / als.ALS_FILES[0]).read_text())["factors"]
    users, user_factors = ridge.read_factors(model_dir / als.ALS_FILES[1], "user_id", dimension)
    tracks, track_factors = ridge.read_factors(model_dir / als.ALS_FILES[2], "track_id", dimension)
    if users != info["users"] or tracks != info["train_tracks"]:
        raise ValueError("ALS factor IDs do not align with the training split.")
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
    _write(run / "result.json", {
        **report, "training_rmse": rmse, "weight_norm": float(np.linalg.norm(weights)),
        "ridge_seconds": fit_seconds, "inference_seconds": inference_seconds, "ridge_peak_mib": _peak_mib(),
        "model_mib": (user_factors.nbytes + track_factors.nbytes + weights.nbytes) / 2**20,
        "ridge_model_mib": weights.nbytes / 2**20, "lsqr": diagnostics,
    })


def _tag_profile(root: Path, run: Path, options: dict) -> None:
    features = Path(options["features"])
    info = json.loads((features / "features.json").read_text())
    alignment = json.loads((features.parent / "interactions.json").read_text())
    interactions = load_npz(features.parent / "interactions.npz")
    if any(alignment[key] != info[key] for key in ("users", "train_tracks")):
        raise ValueError("Tag-profile interaction IDs do not align with the track features.")
    train, validation = (load_npz(features / name) for name in (FEATURE_FILES[0], FEATURE_FILES[2]))
    start = perf_counter()
    ranks, scores, profile = baselines.tag_rankings(
        interactions, train, validation, baselines.TOP_K, baselines.USER_BATCH_SIZE,
    )
    inference = perf_counter() - start - profile["profile_seconds"]
    report = _evaluate(root, run, info, ranks, scores)
    profile = {key: int(value) if isinstance(value, np.integer) else value for key, value in profile.items()}
    _write(run / "result.json", {
        **report, "profile": profile, "inference_seconds": inference, "peak_mib": _peak_mib(),
    })


def _result(kind: str, root: Path, run: Path, options: dict) -> dict:
    path = run / "result.json"
    if not path.is_file():
        _worker(kind, root, run, options)
    return {**json.loads(path.read_text()), "predictions": str(run / "validation.parquet")}


def run_ridge(
    features: Path, parameters: dict, penalty: float, *,
    study: str = "sensitivity", root: Path = ROOT,
) -> dict:
    """Reuse factors and completed fits within one validation experiment."""
    setting = "_".join(f"{name}-{value:g}" for name, value in parameters.items())
    if parameters == als.DEFAULTS:
        model_dir, peak = root / "data/models", None
    else:
        model_dir = features.parent / "als" / setting
        cost_path = model_dir / "cost.json"
        if not cost_path.is_file():
            _worker("als", root, model_dir, parameters)
        peak = json.loads(cost_path.read_text())["als_peak_mib"]
    config = json.loads((model_dir / als.ALS_FILES[0]).read_text())
    run = features / study / setting / f"ridge-{penalty:g}"
    result = _result("ridge", root, run, {
        "features": str(features), "model_dir": str(model_dir),
        "penalty": penalty, "solver": SOLVER,
    })
    return {
        **result, "als": parameters, "ridge_lambda": penalty, "solver": SOLVER,
        "als_seconds": config["training_seconds"], "als_peak_mib": peak,
    }


def run_tag_profile(features: Path, root: Path = ROOT) -> dict:
    """Evaluate the existing Tag-profile method for one training vocabulary."""
    return _result("tag-profile", root, features / "tag-profile", {"features": str(features)})


if __name__ == "__main__":
    kind, root, run, options = sys.argv[1:]
    workers = {
        "als": _train_als, "features": _build_features, "interactions": _build_interactions,
        "ridge": _fit_ridge, "tag-profile": _tag_profile,
    }
    workers[kind](Path(root), Path(run), json.loads(options))
