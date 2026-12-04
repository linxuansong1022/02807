# Music Cold-Start Recommendation

Cold-start listener ranking on the [Music4All-Onion v2](https://zenodo.org/records/15394646) dataset, combining tag-based retrieval (exact Jaccard and MinHash LSH), implicit ALS + Ridge collaborative mapping, and weighted k-means listener clustering with score fusion.

## Structure

```text
.
├── pyproject.toml                   # Python dependencies and notebook group
├── uv.lock                          # Locked dependency versions
├── .python-version                  # Python 3.14
├── docs/
│   └── project.pdf                  # Course project specification
├── notebooks/                       # Project notebooks
│   ├── 01_data_preparation.ipynb    # Standalone data download, cleaning, and sampling
│   ├── 02_collaborative_mapping.ipynb  # Splits, sparse features, baselines, ALS + Ridge, and experiments
│   ├── 03_cold_start_retrieval.ipynb  # Exact and MinHash LSH retrieval and listener ranking
│   └── 04_fusion_and_ablation_study.ipynb  # Listener clustering, score fusion, and ablation tables
├── scripts/
│   ├── data/                        # download_data.py, prepare_data.py, build_splits.py
│   ├── common/                      # features.py, scoring.py, evaluate.py
│   ├── models/                      # baselines.py, als.py, ridge.py, model_selection.py, clustering.py, fusion.py
│   ├── retrieval.py                 # Exact Jaccard and MinHash LSH
│   ├── retrieval_data.py            # Tag sets and split loading for retrieval
│   ├── evaluate_retrieval.py        # Tag-rule tuning and candidate-pool evaluation
│   └── benchmark_retrieval.py       # Catalog-size latency and neighbor recall benchmarks
├── data/                            # Local data, splits, models, and predictions (Git-ignored)
└── reports/                         # Local summaries, figures, retrieval runs, and fusion outputs (Git-ignored)
```

## Dependencies & Setup

- **OS & Disk**: macOS or Linux with `curl`, and at least **8 GB** of free disk space (~2.3 GB raw download plus Parquet intermediates).
- **Python & Package Manager**: Python 3.14 managed via [`uv`](https://docs.astral.sh/uv/getting-started/installation/).
- **Core Packages** (locked in `pyproject.toml` / `uv.lock`): `duckdb`, `implicit`, `matplotlib`, `numpy`, `pyarrow`, `scipy`, plus `jupyterlab` in the `notebook` group.

Install the locked environment from the repository root:

```bash
uv sync --locked --group notebook
```

## How to Run

Run the pipeline steps from the repository root in order:

```bash
# 1. Download, preprocess, and build the fixed 2018 temporal split
uv run --locked python -m scripts.data.download_data
uv run --locked python -m scripts.data.prepare_data
uv run --locked python -m scripts.data.build_splits

# 2. Baselines and ALS + Ridge (validation and held-out test)
uv run --locked python -m scripts.models.baselines --split validation
uv run --locked python -m scripts.models.baselines --split test
uv run --locked python -m scripts.models.als
uv run --locked python -m scripts.models.ridge --split validation
uv run --locked python -m scripts.models.ridge --split test

# 3. Cold-start tag retrieval (exact Jaccard & MinHash LSH)
uv run --locked python -m scripts.evaluate_retrieval

# 4. Listener clustering, fusion, and ablations
uv run --locked python -m scripts.models.fusion --stage tune-a
uv run --locked python -m scripts.models.fusion --stage tune-full
uv run --locked python -m scripts.models.fusion --stage final --split validation
uv run --locked python -m scripts.models.fusion --stage final --split test
```

### Open the Notebooks

Launch JupyterLab from the repository root to run or inspect the four notebooks in `notebooks/`:

```bash
uv run --locked --group notebook jupyter lab
```

> All generated data (`data/`) and run outputs (`reports/`) are local and excluded from Git via `.gitignore`.
