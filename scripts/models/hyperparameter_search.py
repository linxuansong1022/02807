"""Validation-only ALS and Ridge trials with isolated artifacts and process measurements."""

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
from scripts.common.features import ROOT, load_track_features
from scripts.common.scoring import export_predictions
from scripts.models import als, ridge

LSQR_LIMIT = 1000
TRACK_BATCH_SIZE = 64


def _key(data: dict) -> str:
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:20]


def _write_json(path: Path, data: dict) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        name = file.name
    Path(name).replace(path)


def _peak_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 2**10)


def prepare_search(root: Path = ROOT) -> tuple[Path, dict[str, int | float]]:
    """Cache the training and validation TF-IDF matrices under a fingerprinted directory."""
    config, _ = als.verify_als_export(root / "data/models")
    reference = {name: config[name] for name in als.DEFAULTS}
    if reference != als.DEFAULTS:
        raise ValueError("The saved ALS configuration does not match the B reference defaults.")
    inputs = [
        "data/processed/tracks.parquet", "data/splits/eligible_users.parquet",
        "data/splits/train_interactions.parquet", "data/splits/track_splits.parquet",
        "data/splits/ground_truth.parquet", "data/splits/split_config.json", "validation/data_reference.json",
        "scripts/common/features.py", "scripts/common/scoring.py", "scripts/common/evaluate.py",
        "scripts/models/als.py", "scripts/models/ridge.py", "uv.lock",
    ]
    identity = {name: als.artifact_sha256(root / name) for name in inputs}
    cache = root / "data/models/hyperparameter_search" / _key(identity)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "features.json"
    if not manifest.is_file():
        features, tracks, tags = load_track_features("tfidf", root)
        with duckdb.connect() as db:
            users = [user for (user,) in db.execute(
                "SELECT user_id FROM read_parquet(?) ORDER BY user_id",
                [str(root / "data/splits/eligible_users.parquet")],
            ).fetchall()]
        mask = np.diff(features["train"].indptr) > 0
        save_npz(cache / "train.npz", features["train"][mask])
        save_npz(cache / "validation.npz", features["validation"])
        _write_json(manifest, {
            "users": users, "train_tracks": tracks["train"], "validation_tracks": tracks["validation"],
            "usable_rows": np.flatnonzero(mask).tolist(), "vocabulary_size": len(tags),
            "inputs": identity, "array_hashes": {
                name: als.artifact_sha256(cache / name) for name in ("train.npz", "validation.npz")
            },
        })
    saved = json.loads(manifest.read_text())
    if saved["inputs"] != identity or any(
        als.artifact_sha256(cache / name) != digest for name, digest in saved["array_hashes"].items()
    ):
        raise ValueError("Sensitivity feature cache fingerprint mismatch.")
    return cache, reference


def _als_worker(root: Path, run: Path, parameters: dict) -> None:
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    for source, link in ((root / "data/splits", data / "splits"), (root / "validation", run / "validation")):
        if not link.is_symlink():
            link.symlink_to(source, target_is_directory=True)
        if link.resolve() != source.resolve():
            raise ValueError(f"Incorrect experiment input link at {link}")
    model_dir = data / "models"
    if model_dir.is_symlink():
        raise ValueError("The experiment ALS output directory must be local to the run.")
    als.train_als(root=run, show_progress=False, **parameters)
    _write_json(run / "cost.json", {"als_peak_mib": _peak_mib()})


def _ridge_worker(root: Path, run: Path, options: dict) -> None:
    cache = Path(options["cache"])
    info = json.loads((cache / "features.json").read_text())
    model_dir = Path(options["model_dir"])
    config, hashes = als.verify_als_export(model_dir)
    if hashes != options["als_hashes"]:
        raise ValueError("ALS artifacts changed before the Ridge trial.")
    dimension = config["factors"]
    user_ids, users = ridge._read_factors(model_dir / als.ALS_FILES[1], "user_id", dimension)
    track_ids, track_factors = ridge._read_factors(model_dir / als.ALS_FILES[2], "track_id", dimension)
    if user_ids != info["users"] or track_ids != info["train_tracks"]:
        raise ValueError("ALS factor IDs do not align with the verified training split.")
    train = load_npz(cache / "train.npz")
    validation = load_npz(cache / "validation.npz")
    targets = track_factors[info["usable_rows"]]
    penalty = options["ridge_lambda"]
    solver = options.get("solver", {
        "atol": ridge.DEFAULTS["atol"], "btol": ridge.DEFAULTS["btol"], "iter_lim": LSQR_LIMIT,
    })
    start = perf_counter()
    try:
        weights, diagnostics = ridge.fit_weights(train, targets, regularization=penalty, **solver)
    except RuntimeError as error:
        _write_json(run / "result.json", {
            "error": str(error), "ridge_seconds": perf_counter() - start, "ridge_peak_mib": _peak_mib(),
        })
        return
    fit_seconds = perf_counter() - start
    residual = train @ weights - targets
    rmse = float(np.sqrt(np.mean(np.square(residual, dtype=np.float64))))
    start = perf_counter()
    embeddings = validation @ weights
    if not np.isfinite(embeddings).all():
        raise ValueError("Nonfinite validation embeddings.")
    ranked, scores, _ = ridge.rank_tracks(users, embeddings, RANK_CUTOFFS[-1], TRACK_BATCH_SIZE)
    inference_seconds = perf_counter() - start
    predictions = run / "validation.parquet"
    export_predictions(predictions, info["validation_tracks"], user_ids, ranked, scores)
    total, zero, metrics = evaluate(predictions, "validation", root / "data/splits")
    if total != len(info["validation_tracks"]) or total == zero:
        raise ValueError("Validation prediction coverage or ground truth is incomplete.")
    weights_path = run / "ridge_weights.npy"
    np.save(weights_path, weights, allow_pickle=False)
    _write_json(run / "result.json", {
        "metrics": metrics,
        "training_rmse": rmse,
        "weight_norm": float(np.linalg.norm(weights)),
        "ridge_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "ridge_peak_mib": _peak_mib(),
        "model_mib": (users.nbytes + track_factors.nbytes + weights.nbytes) / 2**20,
        "lsqr": diagnostics,
        "validation_tracks": total,
        "zero_listener_tracks": zero,
        "artifact_sha256": {file.name: als.artifact_sha256(file) for file in (predictions, weights_path)},
    })


def _worker(kind: str, root: Path, run: Path, parameters: dict) -> None:
    run.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "scripts.models.hyperparameter_search",
         kind, str(root), str(run), json.dumps(parameters)],
        cwd=root, check=True,
    )


def run_trial(
    cache: Path, parameters: dict, penalty: float, root: Path = ROOT,
) -> dict:
    """Fit or reuse one ALS configuration and evaluate one Ridge penalty on validation."""
    if parameters == als.DEFAULTS:
        model_dir = root / "data/models"
        peak = None  # The existing production fit has no recorded process-peak measurement.
    else:
        run = cache / "als" / _key(parameters)
        if not (run / "cost.json").is_file():
            _worker("als", root, run, parameters)
        model_dir = run / "data/models"
        peak = json.loads((run / "cost.json").read_text())["als_peak_mib"]
    config, hashes = als.verify_als_export(model_dir)
    if {name: config[name] for name in als.DEFAULTS} != parameters:
        raise ValueError("Cached ALS settings differ from the requested trial.")

    identity = {
        "als_factors": config["factor_sha256"], "ridge_lambda": penalty,
        "ridge_defaults": ridge.DEFAULTS, "lsqr_limit": LSQR_LIMIT, "track_batch_size": TRACK_BATCH_SIZE,
    }
    run = cache / "ridge" / _key(identity)
    report = run / "result.json"
    if not report.is_file():
        _worker("ridge", root, run, {
            "cache": str(cache), "model_dir": str(model_dir), "als_hashes": hashes, "ridge_lambda": penalty,
        })
    result = json.loads(report.read_text())
    if any(als.artifact_sha256(run / name) != digest for name, digest in result.get("artifact_sha256", {}).items()):
        raise ValueError("Cached Ridge trial fingerprints do not match.")
    return {
        **result, "als": parameters, "ridge_lambda": penalty,
        "als_seconds": config["training_seconds"], "als_peak_mib": peak,
        "run_directory": str(run.relative_to(root)),
    }


if __name__ == "__main__":
    kind, root, run, parameters = sys.argv[1:]
    workers = {"als": _als_worker, "ridge": _ridge_worker}
    workers[kind](Path(root), Path(run), json.loads(parameters))
