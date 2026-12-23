# Tropical Attention for Network Interdiction

> **Release status:** The computational results have been finalized and audited. The released synthetic evaluation networks have been verified to be independent of the corresponding training datasets. All 1,395 expected evaluation experiments were successfully consolidated, with no missing experiments, duplicate entries, or reported validation errors.

## Overview

This repository contains the source code, experimental data, trained neural network models, and analysis workflow associated with a study investigating learning-based solution approaches for the shortest-path interdiction problem (SPIP).

The study compares three neural network architectures:

- **Tropical Transformer (`tropical_v2`):** A transformer-based architecture using the tropical attention mechanism introduced by Hashemi et al. (2025), adapted to shortest-path interdiction.
- **Edge-Biased Transformer:** A transformer-based architecture incorporating network connectivity into the attention mechanism.
- **Graph Neural Network (GNN):** A graph-based neural network architecture that incorporates network structure through message passing.

The primary objective is to investigate out-of-distribution length generalization: the ability of these architectures to generalize to network instances with substantially longer arc sequences than those encountered during training. The primary experiments use the unfiltered One-In training distribution. Supplementary experiments investigate out-of-distribution parameter values, network topology, training distribution, network filtering, feature normalization, loss formulation, and candidate pool size.

Two learning-based solution approaches are evaluated:

1. **Direct prediction:** Interdicting the highest-scoring feasible arcs identified by the trained neural network, subject to the interdiction budget.
2. **Candidate search:** Using the trained neural network to identify a restricted pool of promising interdiction arcs and subsequently evaluating feasible interdiction combinations within that pool.

Although the source code also supports maximum-flow and minimum-cost-flow interdiction problems, the experiments associated with this manuscript focus exclusively on shortest-path interdiction.

### Network Data Sources

The real-world transportation network instances were derived from the following sources:

- [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks): Transportation benchmark networks used for real-world training and evaluation instances.
- Israeli and Wood (2002), *Shortest-Path Network Interdiction*: The benchmark network construction methodology adapted to generate structured grid evaluation networks.
- A United States rail and road logistics network supplied as instructional material at the Naval Postgraduate School.

The generated interdiction instances incorporate study-specific source--sink selections, arc traversal costs, and interdiction penalty calculations.

## Repository Structure

```text
tropical-attention-interdiction/
├── analysis/
│   ├── build_master_results.py
│   ├── verify_evaluation_results.py
│   ├── final_evaluation_results_journal.ipynb
│   ├── training_data_dist.ipynb
│   └── evaluation_data_dist.ipynb
├── data/
│   ├── real_world_data/
│   ├── generate_data.py
│   ├── generate_filtered_data.py
│   ├── generate_external_data.py
│   ├── generate_wood_data.py
│   ├── interdiction_data.py
│   ├── random_networks.py
│   └── real_world_networks.py
├── evaluation/
│   ├── evaluate.py
│   ├── generate_evaluation_graphs.py
│   ├── generate_filtered_evaluation_graphs.py
│   ├── interdiction_visualization.py
│   └── metrics.py
├── evaluation_graphs/
├── experiments/
│   └── train.py
├── models/
├── optimization/
│   └── mip.py
├── results/
├── saved_models/
├── figures/                         # Generated analysis outputs
├── tables/                          # Generated analysis outputs
├── requirements.txt
├── requirements-analysis.txt
└── README.md
```

The primary directories are organized as follows:

| Directory | Description |
|---|---|
| `analysis/` | Results consolidation, statistical analysis, network characterization, and manuscript figure and table generation |
| `data/` | Network generation, preprocessing, feature construction, and real-world network data |
| `evaluation/` | Model evaluation, candidate search, performance metrics, and network visualization |
| `evaluation_graphs/` | Finalized evaluation network instances |
| `experiments/` | Neural network training procedures |
| `models/` | Neural network architecture implementations |
| `optimization/` | Mathematical programming formulations and exact solution procedures |
| `results/` | Experimental results, training logs, training summaries, and saved dataset partitions |
| `saved_models/` | Trained neural network checkpoints |
| `figures/` | Generated figures |
| `tables/` | Generated summary tables |

Large experimental artifacts are distributed separately through the release assets. The structure above omits the six primary training JSON files, which are extracted directly into the repository root. Generated output directories may be created during analysis.

## Software Requirements

The experimental software environment uses Python 3.12.13.

Two dependency files are provided to accommodate different reproduction objectives:

- `requirements-analysis.txt`: Dependencies required to reproduce the manuscript figures, tables, and statistical analyses.
- `requirements.txt`: Dependencies required for network generation, neural network training, model evaluation, and optimization.

The primary software packages used for the computational experiments include:

| Software | Version |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.6.0 |
| Tropical GEMM | 0.1.0 |
| NetworkX | 3.4.2 |
| Pyomo | 6.10.0 |
| HiGHS (highspy) | 1.15.1 |
| NumPy | 2.2.4 |
| Pandas | 2.2.3 |
| SciPy | 1.15.2 |
| Scikit-learn | 1.6.1 |
| Matplotlib | 3.10.1 |
| PyArrow | 26.0.1 |
| Schedule-Free | 1.4.1 |

The reported computational experiments and released optimization implementation use Pyomo with the open-source HiGHS solver.

## Installation

Clone the repository and navigate to its root directory:

```bash
git clone https://github.com/EmmaDAllen/tropical-attention-interdiction.git
cd tropical-attention-interdiction
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Alternatively, activate the environment on Windows using PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies appropriate to the desired reproduction workflow.

For manuscript analysis only:

```bash
python -m pip install -r requirements-analysis.txt
```

For model training, evaluation, and optimization:

```bash
python -m pip install -r requirements.txt
```

GPU-enabled execution requires an appropriate PyTorch installation and compatible CUDA environment. A CUDA-capable GPU is recommended for replicating the original neural network training and large-network evaluation experiments.

## Experimental Data and Model Availability

Large datasets, evaluation results, and trained model checkpoints are distributed separately through the repository's [Releases page](../../releases). Download only the assets required for your chosen reproduction workflow.

The experimental assets include:

| Release asset | Description |
|---|---|
| `final_results.parquet` | Consolidated finalized evaluation results used by the analysis notebook |
| `training_datasets.tar.gz` | Eight finalized training datasets |
| `model_checkpoints.tar.gz` | 150 trained neural network checkpoints |
| `evaluation_graphs.tar.gz` | Nine finalized evaluation datasets |
| `raw_evaluation_results.tar.gz` | Individual finalized evaluation result files used to construct the consolidated dataset |
| `SHA256SUMS.txt` | SHA-256 checksums for verifying downloaded experimental assets |

Training logs, training summaries, and saved dataset partitions are included directly in the repository. The finalized analysis notebook reports 2,493,450 evaluation observations in the consolidated dataset:

| Candidate pool configuration | Observations |
|---|---:|
| Standard (K+4) | 1,997,550 |
| Sensitivity (K+3) | 247,950 |
| Sensitivity (K+5) | 247,950 |
| **Total** | **2,493,450** |

Here K denotes the interdiction budget. Candidate-pool sensitivity uses the corrected mixed filtered training distribution.

After downloading the desired archives, extract them from the repository root to preserve the directory structure expected by the source code.

For example:

```bash
tar -xzf training_datasets.tar.gz
tar -xzf model_checkpoints.tar.gz
tar -xzf evaluation_graphs.tar.gz
```

These examples assume the downloaded archives are in the repository root. If stored elsewhere, substitute their actual paths. Do not extract the training archive into `data/` or the evaluation archive into `evaluation_graphs/`; the archives already encode the required directory structure.

The verified training archive contains six primary JSON files at the repository root and two specialized JSON files under `data/`:

| Location after extraction | Files |
|---|---|
| Repository root | `training_data_shortest_path_onein_reps100.json`, `training_data_shortest_path_onein_filtered.json`, and the four corrected mixed-topology datasets |
| `data/` | `training_data_shortest_path_wood_only_6000.json`, `training_data_shortest_path_external_only_6000.json` |

All nine evaluation datasets are extracted into `evaluation_graphs/`. In particular, the OOD-length datasets are named `shortest_path_ood_size_graphs.pkl` and `shortest_path_ood_size_filtered_graphs.pkl` (without a numeric suffix).

The archive contents can be inspected without extraction:

```bash
tar -tzf training_datasets.tar.gz
tar -tzf evaluation_graphs.tar.gz
```

The integrity of downloaded release assets can be verified using:

```bash
sha256sum -c SHA256SUMS.txt
```

When checking the complete checksum manifest, all listed assets must be present in the current directory. Verify downloaded files before moving them to their final locations or extracting them. On Windows, the corresponding SHA-256 hash can be calculated using `Get-FileHash -Algorithm SHA256 <filename>` in PowerShell and compared against the manifest.

## Reproducing Manuscript Results

The consolidated manuscript evaluation figures, tables, and statistical analyses are reproduced using:

```text
analysis/final_evaluation_results_journal.ipynb
```

This is the recommended reproduction workflow for researchers interested in examining the experimental findings without repeating the original neural network training and evaluation experiments.

### Step 1: Install Analysis Dependencies

```bash
python -m pip install -r requirements-analysis.txt
```

### Step 2: Download Consolidated Results

Download `final_results.parquet` from the Releases page and place it in:

```text
results/final_results.parquet
```

The original training and evaluation graph archives are not required for the consolidated evaluation analyses described below. See the separate network-characterization workflow to recompute the structural statistics.

### Step 3: Execute the Analysis Notebook

Launch Jupyter from the repository root:

```bash
jupyter notebook
```

Open:

```text
analysis/final_evaluation_results_journal.ipynb
```

Restart the notebook kernel and execute all cells in sequence.

The notebook contains analyses of:

- In-distribution solution quality.
- Out-of-distribution length generalization.
- Out-of-distribution parameter generalization.
- Generalization to structured and real-world networks.
- Candidate search effectiveness.
- Computational performance and speedup.
- Training distribution sensitivity.
- Network filtering sensitivity.
- Loss function sensitivity.
- Feature normalization sensitivity.
- Specialized training distributions.
- Candidate pool size sensitivity.
- Neural network training performance.

Generated figures and tables are saved to the designated output directories within the repository.

Reproducing the consolidated statistical results does not require a GPU or an optimization solver.

### Reproducing Network Structural Characteristics

The following notebooks support the structural characterization and feature normalization analyses reported in the manuscript and appendices:

- `analysis/training_data_dist.ipynb`: Training-network characteristics for the filtered and unfiltered One-In distributions, and feature-value statistics for the corrected mixed filtered training distribution.
- `analysis/evaluation_data_dist.ipynb`: Evaluation-network characteristics, including the filtered and unfiltered OOD-length distributions.

The analyses distinguish minimum hop count (the minimum number of arcs, irrespective of cost), minimum-cost path arc count (the number of arcs along a minimum-cost path), and shortest-path cost.

To recompute these results, download `training_datasets.tar.gz` and `evaluation_graphs.tar.gz`, extract them from the repository root as described above, and use the analysis dependencies. Launch Jupyter from the repository root, open each notebook within `analysis/`, and run its cells in order. The training notebook accesses primary JSON datasets from the repository root; the evaluation notebook accesses PKL datasets in `evaluation_graphs/`. Previously computed notebook outputs can be inspected without downloading the graph archives.

The original data and pretrained models are not needed merely to inspect the saved notebook outputs. Only trusted pickle files and checkpoints should be loaded.


### Evaluation Data Verification

The released synthetic evaluation datasets were audited to verify independence from the training datasets and consistency between evaluation graph files and individual evaluation results.

After downloading and extracting `training_datasets.tar.gz`, `evaluation_graphs.tar.gz`, and `raw_evaluation_results.tar.gz` from the repository root, run:

​```bash
python analysis/verify_evaluation_results.py --source results
​```

The verification procedure checks the expected synthetic evaluation datasets and their corresponding result files. The finalized experiments passed all synthetic evaluation graph audits and all 900 expected synthetic evaluation result-file checks.


## Reconstructing the Consolidated Evaluation Dataset

The individual finalized evaluation result files are also provided for researchers interested in reconstructing the consolidated dataset.

The consolidation script is located at:

```text
analysis/build_master_results.py
```

The script combines finalized experimental results across model architectures, training distributions, training seeds, evaluation distributions, and candidate search configurations.

It also performs completeness and data quality checks and produces audit reports documenting the included experiments.

The consolidated output is stored as:

```text
results/final_results.parquet
```

After downloading and extracting `raw_evaluation_results.tar.gz`, run the consolidation script from the repository root (assuming the archive preserves the `results/` directory structure):

```bash
python analysis/build_master_results.py --source results
```

Review the generated audit reports for missing experiments, duplicate results, and data quality issues before using the consolidated dataset. Confirm that the reconstructed result has 2,493,450 observations and that the candidate configuration counts match those reported above. The command is an example; confirm the supported arguments and the raw archive layout before executing it.

The script's available command-line arguments can be inspected using:

```bash
python analysis/build_master_results.py --help
```

## Experimental Design

### Training Distributions

Eight unique training datasets are provided. These datasets support ten experimental training configurations.

| Training configuration | Description |
|---|---|
| `onein_reps100` | Baseline One-In synthetic network distribution |
| `onein_filtered` | Filtered One-In synthetic network distribution |
| `mixed_55_15_reps100_corrected` | Mixed-topology training distribution |
| `mixed_60_10_reps100_corrected` | Alternative mixed-topology training distribution |
| `mixed_55_15_filtered_reps100_corrected` | Mixed-topology distribution incorporating filtered networks |
| `mixed_filtered_corrected` | Mixed-topology distribution incorporating filtered One-In networks |
| `mixed_filtered_graphloss` | Graph-balanced loss sensitivity experiment |
| `mixed_filtered_normmax` | Feature normalization sensitivity experiment |
| `wood_only_6000` | Specialized training using Wood networks |
| `external_only_6000` | Specialized training using real-world transportation networks |

The graph-balanced loss and feature normalization sensitivity experiments reuse the `mixed_filtered_corrected` training dataset. The revised feature normalization uses the observed maximum arc cost (55) and interdiction penalty (157); the updated training implementation enables this normalization for both `mixed_filtered_normmax` and `external_only_6000`. Checkpoint selection uses edge-averaged validation BCE for both loss formulations.

The `corrected` suffix identifies the finalized versions of all four mixed-topology training distributions: `mixed_55_15_reps100_corrected`, `mixed_60_10_reps100_corrected`, `mixed_55_15_filtered_reps100_corrected`, and `mixed_filtered_corrected`. The associated models were retrained and reevaluated. The release is intended to contain the finalized datasets and associated results rather than superseded versions.

### Training Replications

Each of the three evaluated neural network architectures is trained under five training replications for each of the ten experimental training configurations, resulting in 150 best-validation-loss model checkpoints. Replication 1 uses the base experiment tag and random seed 1; replications 2–5 append `_v2` through `_v5` and use the corresponding random seeds.

### Training and Validation Partitions

The training procedure uses a 70/15/15 training, validation, and testing split grouped by underlying graph, so interdiction-budget variants of a graph remain in the same partition. The fixed partition seed is 1, independent of the model training replication. The saved partitions record the graph-level assignments for reproducibility. The fixed partition seed is used across architectures and training replications for each training distribution.

## Training Neural Network Models

Install `requirements.txt` and download and extract `training_datasets.tar.gz` from the repository root before training. The two specialized training datasets are supplied directly; their original dedicated generation scripts are not included. The released checkpoints represent the best validation-loss states rather than the final-epoch states.

**Caution:** Retraining with existing experiment tags can overwrite released checkpoints and training records. Use a separate working copy if preserving the original artifacts is important.

### Training an Individual Model

All commands should be executed from the repository root with the appropriate Python environment activated.

For example, to train the Tropical Transformer using the mixed filtered training distribution:

```bash
PYTHONPATH=. python -u experiments/train.py \
    tropical_v2 shortest_path mixed_filtered_corrected
```

The training script accepts the following positional arguments:

| Argument | Description |
|---|---|
| `model_type` | Neural network architecture: `tropical_v2`, `edge_transformer`, or `gnn` |
| `problem_type` | Network interdiction problem type; use `shortest_path` to reproduce this study |
| `experiment_tag` | Identifier specifying the training configuration and replication |

### Reproducing the Five-Seed Training Experiments

Each neural network architecture is trained under five training replications. The first replication uses the base experiment tag, while subsequent replications use the suffixes `_v2` through `_v5`.

The following Bash commands reproduce all 15 training runs associated with the mixed filtered training configuration:

```bash
MODELS=("tropical_v2" "edge_transformer" "gnn")
BASE_TAG="mixed_filtered_corrected"

for SEED in 1 2 3 4 5; do
    EXPERIMENT_TAG="$BASE_TAG"

    if [[ "$SEED" -gt 1 ]]; then
        EXPERIMENT_TAG="${BASE_TAG}_v${SEED}"
    fi

    for MODEL in "${MODELS[@]}"; do
        PYTHONPATH=. python -u experiments/train.py \
            "$MODEL" shortest_path "$EXPERIMENT_TAG"
    done
done
```

The commands above execute the training runs sequentially and are adapted from the original SLURM scripts. To reproduce the primary One-In training experiments, set `BASE_TAG="onein_reps100"` instead. The commands have not been independently rerun as part of this release review. The original experiments used SLURM job arrays to parallelize independent training runs on the Naval Postgraduate School high-performance computing system.

Model checkpoints are saved in `saved_models/`, while training logs, training summaries, and dataset partitions are saved in `results/`.

Pretrained checkpoints are provided as release assets, allowing researchers to evaluate the models without repeating the training experiments.

## Evaluating Pretrained Models

Install `requirements.txt` and download and extract `model_checkpoints.tar.gz` and `evaluation_graphs.tar.gz` from the repository root. The examples below use Bash and should be run from the repository root with the Python environment activated.

**Caution:** Repeating an evaluation using the same experiment and evaluation tags can overwrite existing result CSVs. Preserve the original results in a separate working copy.

### Evaluating an Individual Model

For example, to evaluate a pretrained Tropical Transformer on the unfiltered out-of-distribution length evaluation dataset:

```bash
PYTHONPATH=. python -u evaluation/evaluate.py \
    tropical_v2 shortest_path ood_size \
    mixed_filtered_corrected eval_unfiltered
```

To evaluate the same model on the corresponding filtered evaluation dataset:

```bash
PYTHONPATH=. python -u evaluation/evaluate.py \
    tropical_v2 shortest_path ood_size \
    mixed_filtered_corrected eval_filtered
```

The evaluation script accepts the following positional arguments:

| Argument | Description |
|---|---|
| `model_type` | Neural network architecture |
| `problem_type` | Network interdiction problem type |
| `eval_mode` | Evaluation distribution |
| `experiment_tag` | Training configuration and replication associated with the pretrained checkpoint |
| `evaluation_tag` | Optional evaluation identifier specifying filtered or unfiltered synthetic evaluation networks |
| `candidate_pool_extra` | Optional number of additional candidate arcs beyond the interdiction budget. Defaults to 4 |

The available evaluation configurations are:

| Evaluation distribution | `eval_mode` | `evaluation_tag` |
|---|---|---|
| In-distribution | `id_new` | `eval_unfiltered` |
| Filtered in-distribution | `id_new` | `eval_filtered` |
| OOD length | `ood_size` | `eval_unfiltered` |
| Filtered OOD length | `ood_size` | `eval_filtered` |
| OOD parameter values | `value_ood` | `eval_unfiltered` |
| Filtered OOD parameter values | `value_ood` | `eval_filtered` |
| Wood networks | `wood` | Omitted |
| Alternative Wood penalty configuration | `wood_exp` | Omitted |
| External networks | `external` | Omitted |

### Reproducing the Five-Seed Evaluation Experiments

The following Bash commands evaluate all three model architectures and five training replications associated with the mixed filtered training configuration across all nine evaluation distributions.

```bash
MODELS=("tropical_v2" "edge_transformer" "gnn")
BASE_TAG="mixed_filtered_corrected"

for SEED in 1 2 3 4 5; do
    EXPERIMENT_TAG="$BASE_TAG"

    if [[ "$SEED" -gt 1 ]]; then
        EXPERIMENT_TAG="${BASE_TAG}_v${SEED}"
    fi

    for MODEL in "${MODELS[@]}"; do

        # Unfiltered synthetic evaluation
        for EVAL_MODE in id_new value_ood ood_size; do
            PYTHONPATH=. python -u evaluation/evaluate.py \
                "$MODEL" shortest_path "$EVAL_MODE" \
                "$EXPERIMENT_TAG" eval_unfiltered
        done

        # Filtered synthetic evaluation
        for EVAL_MODE in id_new value_ood ood_size; do
            PYTHONPATH=. python -u evaluation/evaluate.py \
                "$MODEL" shortest_path "$EVAL_MODE" \
                "$EXPERIMENT_TAG" eval_filtered
        done

        # Structured and real-world networks
        for EVAL_MODE in wood wood_exp external; do
            PYTHONPATH=. python -u evaluation/evaluate.py \
                "$MODEL" shortest_path "$EVAL_MODE" \
                "$EXPERIMENT_TAG"
        done

    done
done
```

This procedure is intended to produce 135 individual evaluation result files for the specified training configuration, provided all runs complete successfully:

- Three neural network architectures.
- Five training replications.
- Nine evaluation distributions.

Evaluation results are saved as CSV files in `results/`. Each file contains instance-level solution quality metrics and computational performance measurements.

The original evaluation experiments were parallelized using SLURM job arrays. The commands above execute sequentially and may require substantial computational time.

Previously generated evaluation results are provided as release assets, allowing researchers to reproduce the manuscript analyses without repeating these evaluations.

The example above covers the mixed filtered configuration. To reproduce the primary experiments, set `BASE_TAG="onein_reps100"`. The specialized Wood-only and external-only configurations were evaluated on their corresponding Wood and external benchmark distributions, respectively, rather than the full nine-distribution suite. Candidate-pool sensitivity experiments reuse the corrected mixed filtered checkpoints and vary the number of additional candidate arcs. The standard candidate pool uses up to K+4 arcs, where K denotes the interdiction budget; the sensitivity study considers K+3 and K+5. The corresponding finalized results are available in the consolidated and raw evaluation assets.

## Computational Environment

The original training and evaluation experiments used SLURM job arrays on the Naval Postgraduate School Hamming high-performance computing system. The following resources were requested in the mixed filtered experiment job scripts:

| Resource | Training | Evaluation |
|---|---|---|
| GPUs per task | 1 (type unspecified in script) | 1 NVIDIA A40 |
| CPUs per task | 8 | 8 |
| Requested memory | 128G | 128G |
| Wall-time limit | 40 hours | 24 hours |
| Array tasks | 15 | 15 |
| Maximum concurrent tasks | 3 | 3 |

These are requested resources and scheduling limits, not measured runtimes or utilization. Actual runtimes are recorded in the released training summaries and evaluation results. Hardware, numerical libraries, GPU implementations, and solver settings may affect repeated runs. The original reported experiments and the released optimization implementation use Pyomo with HiGHS.

## Network Generation and Data Sources

The source code includes synthetic One-In and mixed-topology generation, filtered network generation, Wood benchmark generation, and real-world network preprocessing. The finalized training datasets and evaluation graphs are supplied directly to enable reproduction without regenerating every instance. The specialized Wood-only and external-only generation scripts and original SLURM submission scripts are not part of the release.

Network source references, attribution, applicable licenses, and redistribution permissions must be confirmed and documented before publication.

## Citation and Acknowledgments

### Network Interdiction Study

Manuscript citation details will be added when available.

### Tropical Attention

The Tropical Transformer in this study builds on the tropical attention methodology of Hashemi, Pasque, Teska, and Yoshida (2025). Their original work and official implementation are acknowledged as the foundation for the attention mechanism. This repository applies the methodology to learning-based shortest-path interdiction, including task-specific network representations, training, evaluation, and candidate search.

Hashemi, B., Pasque, K., Teska, C., & Yoshida, R. (2025). Tropical attention: Neural algorithmic reasoning for combinatorial algorithms. *Advances in Neural Information Processing Systems*, 38.

- [Original paper (NeurIPS 2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8e0be7875ffe7dcfea07e35c79e1a923-Abstract-Conference.html)
- [Official Tropical Attention GitHub repository](https://github.com/Baran-phys/Tropical-Attention)

```bibtex
@inproceedings{hashemi2025tropical,
  title     = {Tropical Attention: Neural Algorithmic Reasoning for Combinatorial Algorithms},
  author    = {Hashemi, Baran and Pasque, Kurt and Teska, Chris and Yoshida, Ruriko},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2025}
}
```

The associated tropical matrix multiplication backend is available at [TensorBFS/tropical-gemm](https://github.com/TensorBFS/tropical-gemm). Consult the upstream repositories for their licensing and attribution requirements.

## License and Release Permissions

Software licensing, third-party data redistribution permissions, and applicable NPS public-release requirements remain to be confirmed before public distribution. Serialized PyTorch checkpoints and Python pickle files should only be loaded from trusted sources.
