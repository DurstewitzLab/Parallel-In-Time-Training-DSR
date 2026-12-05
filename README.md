# **Parallel-in-Time Training of Recurrent Neural Networks for Dynamical Systems Reconstruction [NeurIPS 2026 Spotlight]**

arXiv: <https://arxiv.org/abs/2605.12683>\
OpenReview: <https://openreview.net/forum?id=uhe6KW6jyO#discussion>\
NeurIPS: <https://neurips.cc/virtual/2026/loc/sydney/poster/148849>

## 1 Setup and usage

The entire project is written in [Python](https://www.python.org/) using [JAX](https://docs.jax.dev/) and [Equinox](https://docs.kidger.site/equinox/). Experiments are configured with [Hydra](https://hydra.cc/). DEER code ([`deer.py`](src/solvers/deer.py)) is adapted from the implementation provided in [Gonzalez et al. (2024)](https://github.com/lindermanlab/elk/blob/main/elk/algs/deer.py). Original by [Lim et al. (2024)](https://github.com/machine-discovery/deer).

### 1.1 Installation

Python 3.13 or newer is required. The project uses [uv](https://docs.astral.sh/uv/), which installs the locked dependencies into a local environment. From the repository root, run

```bash
uv sync
```

By default, this installs JAX with CUDA 13 support.

The datasets used in the paper (see 2.6) are not tracked by this repository. To download them into the folder `data`, run

```bash
curl -fL -o data.zip https://github.com/DurstewitzLab/Parallel-In-Time-Training-DSR/releases/download/data-v1/data.zip
unzip data.zip && rm data.zip
```

### 1.2 Ready-to-use experiment configs

#### Running experiments

The folder `paper_configs` holds one config per experiment, and `train_scripts` a matching bash script to run it. For example, to train all models of the Lorenz-63 quasi-DEER experiment (Fig. 2), run

```bash
train_scripts/train_Fig2.sh
```

which queues 20 runs for each of the 4 settings on GPU 0. Results are written to `results/grid_search/<run_id>`. For details on settings see [config.yaml](configs/config.yaml), which lists and explains every setting.

Arguments are passed on as Hydra overrides. For example, to distribute the runs over two GPUs, call

```bash
train_scripts/train_Fig2.sh 'grid_search.device_assignments=[0,1]'
```

The scripts set the GPUs on the command line, so changing them in a config file (e.g. [`Fig2.yaml`](paper_configs/Fig2.yaml)) has no effect when using the scripts.
The entry points can also be called directly, in which case the GPUs stored in the config are used unless overridden:

```bash
uv run python grid_search.py --config-path paper_configs --config-name Fig2 'grid_search.device_assignments=[0]'
```

Config files that only train a single model can be called through [`train.py`](train.py), which stores results under `results/runs/<run_id>`.
The configs expect the datasets in the folder `data`. The following configs are supplied:

| Config | Dataset | Model | Training | Entry point | Script |
|---|---|---|---|---|---|
| [`Fig2`](paper_configs/Fig2.yaml) | Lorenz-63 | shPLRNN | GTF-DEER, full and quasi-Newton | `grid_search.py` | [`train_Fig2.sh`](train_scripts/train_Fig2.sh) |
| [`Fig3A_lor96`](paper_configs/Fig3A_lor96.yaml) | Lorenz-96 | shPLRNN | GTF-DEER | `grid_search.py` | [`train_Fig3A_lor96.sh`](train_scripts/train_Fig3A_lor96.sh) |
| [`lor96_agtf`](paper_configs/lor96_agtf.yaml) | Lorenz-96 | shPLRNN | GTF-DEER, adaptive $\alpha$ | `train.py` | [`train_lor96_agtf.sh`](train_scripts/train_lor96_agtf.sh) |
| [`Fig3A_bn`](paper_configs/Fig3A_bn.yaml) | Bursting neuron | shPLRNN | GTF-DEER | `grid_search.py` | [`train_Fig3A_bn.sh`](train_scripts/train_Fig3A_bn.sh) |
| [`Fig3B_shplrnn_lowrank`](paper_configs/Fig3B_shplrnn_lowrank.yaml) | Lorenz-96 | low-rank shPLRNN | GTF-DEER | `grid_search.py` | [`train_Fig3B_shplrnn_lowrank.sh`](train_scripts/train_Fig3B_shplrnn_lowrank.sh) |
| [`Fig3B_lssm`](paper_configs/Fig3B_lssm.yaml) | Lorenz-96 | SSM, diagonal recurrence | parallel scan | `grid_search.py` | [`train_Fig3B_lssm.sh`](train_scripts/train_Fig3B_lssm.sh) |
| [`Fig3B_dlssm`](paper_configs/Fig3B_dlssm.yaml) | Lorenz-96 | SSM, full recurrence | parallel scan | `grid_search.py` | [`train_Fig3B_dlssm.sh`](train_scripts/train_Fig3B_dlssm.sh) |
| [`deng_hines`](paper_configs/deng_hines.yaml) | Deng-Hines | shPLRNN | GTF-DEER | `grid_search.py` | [`train_deng_hines.sh`](train_scripts/train_deng_hines.sh) |
| [`deng_hines_lssm`](paper_configs/deng_hines_lssm.yaml) | Deng-Hines | SSM, diagonal recurrence | parallel scan | `grid_search.py` | [`train_deng_hines_lssm.sh`](train_scripts/train_deng_hines_lssm.sh) |
| [`neurophysdata`](paper_configs/neurophysdata.yaml) | Neurophysiological recordings | shPLRNN | GTF-DEER | `grid_search.py` | [`train_neurophysdata.sh`](train_scripts/train_neurophysdata.sh) |

#### Evaluating experiments

The folder `eval_scripts` holds one script per dataset, with the evaluation settings used in the paper. For example, to evaluate the runs from the example above, run

```bash
eval_scripts/eval_lorenz63.sh --results-dir results/grid_search/Fig2 --device 0
```

To evaluate only some settings of a grid search, add e.g. `--settings 'odPO_*'`. The scripts for Lorenz-96, the bursting neuron and Deng-Hines evaluate on the held-out trajectories (see 2.6).

## 2 General code documentation

### 2.1 Running single trainings

Single trainings are started with `train.py`. For custom runs, we recommend creating a config file that inherits the [default settings](configs/config.yaml), which also document the available arguments, and lists only what should differ from them. For example, to train a 5D shPLRNN with 50 hidden units on Lorenz-63 using GTF-DEER with constant $\alpha=0.15$, create `user_configs/my_run.yaml` (the folder `user_configs` is ignored by git):

```yaml
defaults:
  - config    # inherit the default settings
  - _self_

hydra:
  searchpath:
    - file://configs

run_id: "my_run"
device: "0"

data:
  path: "data/lorenz-63-dataset.npy"
  eval_path: null

model:
  name: shPLRNN
  latent_dim: 5
  hidden_dim: 50
  use_tanh_A: true
  initialization:
    type: slow_init
    target_A: 0.9

training:
  method: gtf_deer
  sequence_length: 1024
  gtf:
    alpha: 0.15
    warmup_steps: 1024
```

Then start the training from the repository root with

```bash
uv run python train.py --config-path user_configs --config-name my_run
```

Single arguments can still be overridden from the command line, e.g. to try a different $\alpha$:

```bash
uv run python train.py --config-path user_configs --config-name my_run run_id=my_run_alpha0.3 training.gtf.alpha=0.3
```

Keys that the config does not define are added with a leading `+`. Choose a new `run_id` for each run: `train.py` refuses to start if `results/runs/<run_id>` already contains checkpoints. With `run_id: null`, a name with a timestamp is generated. You can also start from a copy of one of the paper configs (see 1.2). These are self-contained and do not fall back to the default settings.

Run all commands from the repository root: `--config-path` and the `searchpath` above are resolved relative to it.

Checkpoints, TensorBoard logs and the resolved config are saved to `results/runs/<run_id>`. To monitor training, run

```bash
uv run tensorboard --logdir results
```

### 2.2 Multiple runs + grid search

To run multiple trainings in parallel, e.g. when grid searching hyperparameters, use `grid_search.py`. Hyperparameters to be searched are listed under `grid_search.params`, each with a `label` used in the run name and the `values` to try. Adding the following lines to a config like the one in 2.1 prepares $3\times2$ settings with 5 runs each, distributed over two GPUs. Start it with `uv run python grid_search.py --config-path user_configs --config-name my_grid`.

```yaml
run_id: "grid_search_alpha_and_sequence_length"

grid_search:
  enabled: true
  num_runs_per_config: 5
  num_workers: 1
  device_assignments: ["0", "1"]
  params:
    training.gtf.alpha:
      label: "a"
      values: [0.05, 0.1, 0.2]
    training.sequence_length:
      label: "sl"
      values: [1024, 4096]
```

- `device_assignments` determines the number of parallel workers (one per entry). If it is empty, `num_workers` workers are started, all on `device`. With `device: cpu`, `device_assignments` is ignored and `num_workers` CPU workers are started.
- Hyperparameters listed together in `coupled_groups` are varied jointly instead of forming all combinations. The Fig. 3A configs use this to vary sequence length, batch size and warm-up together.
- The output folder is `results/grid_search/<run_id>`. If it already exists, you are asked whether to delete it before the search starts; otherwise the search stops with an error.
- External inputs (`data.externals_path`) are used exactly as in `train.py`.

### 2.3 Evaluating experiments

The dataset scripts in `eval_scripts` wrap [`evaluate.py`](eval_scripts/evaluate.py), which can also be called directly:

```bash
uv run python eval_scripts/evaluate.py --results-dir results/runs/my_run \
    --metric-names state_space_divergence_gmm_with_delays \
    --metric-kwarg state_space_divergence_gmm_with_delays.m=3 \
    --metric-kwarg state_space_divergence_gmm_with_delays.tau=10 \
    --generation-multiplier 3 --device 0
```

`--results-dir` accepts single runs, a folder of runs, entire grid searches or a single grid-search setting, and several directories at once. The script reports the selected metrics and the forecast RMSE, aggregated over runs as both mean ± SEM and median ± MAD, and saves raw and aggregated results as `.csv` files to the results directory. Runs whose evaluation fails are counted in a "Failed" column. Models are evaluated in the precision they were trained with (`use_float64`).

Both $D_{stsp}$ and the forecast start from a fully forced warmup on the data (solved with DEER for GTF-DEER models); the trajectories after the warmup are generated sequentially.

Available metrics are the Gaussian Mixture Model (GMM) approximation of the state space divergence $D_{stsp}$ ([`state_space_divergence_gmm`](src/metrics/stsp_gmm.py)) and its variant on delay-embedded trajectories ([`state_space_divergence_gmm_with_delays`](src/metrics/stsp_gmm.py)), where `m` is the embedding dimension and `tau` the delay.

Note: Metric settings are *not* inferred from the training runs and have to be passed using `--metric-kwarg`. Warm-up, forecast and data settings are read from the config of each run, unless overridden (see `--help`).

### 2.4 Models

Nonlinear models (`training.method` set to `gtf` or `gtf_deer`, selected by `model.name`)

- shallow PLRNN (Hess et al. 2023) → [`shPLRNN`](src/models/reformulated.py)
- shallow PLRNN with low-rank connectivity, with rank set by `model.w2_rank` → [`shPLRNNLowRank`](src/models/reformulated.py)

Linear recurrences (`training.method` set to `ssm_parallel`, selected by `model.recurrent.name`)

- diagonal recurrence → [`DiagonalLinearRecurrence`](src/models/recurrent.py)
- full recurrence matrix → [`FullLinearRecurrence`](src/models/recurrent.py)
- diagonal recurrence with normalized input gain → [`GainNormalizedDiagonalLinearRecurrence`](src/models/recurrent.py)

Observation model choices

- Linear mapping (for nonlinear models) → [`LinearObs`](src/models/obs.py)
- Shallow PLRNN readout (for linear recurrences) → [`shPLRNNObs`](src/models/obs.py)

### 2.5 Training methods guide

The training method is set by `training.method`. All methods are optimized with RAdam; [config.yaml](configs/config.yaml) lists every setting with a short explanation.

#### GTF-DEER

Set `training.method=gtf_deer` to train nonlinear models parallel in time. The teacher-forced trajectory is computed with DEER.

- The solver is controlled by the arguments in `training.deer`:
  - `quasi`: use diagonal Jacobians (quasi-Newton) instead of full Jacobians.
  - `targets_as_init`: initialize the Newton iterations with the observations projected into latent space.
  - `latent_warmstart` (experimental): initialize with the latent states from previous training steps instead. Overrides `targets_as_init`. Can decrease number of Newton iterations significantly in partially observed settings.
  - `freeze_prefix` (experimental): freeze the converged part of the trajectory, which guarantees convergence in at most $T$ iterations (worst-case O(T logT) scaling).
  - `use_custom_jacobian`: use the analytic Jacobians of the model.
  - `tol`: convergence tolerance.
  - `scan_backend`: use `"distributed"` to split a sequence across several GPUs (see 2.7).
- To stop runs in which the solver converges too slowly, enable `training.abort`.

#### Generalized Teacher Forcing (GTF)

Set `training.method=gtf` to train the same models with a sequential scan. The arguments in `training.gtf` apply to both `gtf` and `gtf_deer`.

- To train with constant $\alpha$ throughout training, set `alpha` to the desired value and `adaptive_alpha=false`.
- To train with adaptive GTF (aGTF), set `adaptive_alpha=true`, `alpha` to the desired initial value, and choose an `alpha_estimation_method` (see [src/training/alpha_estimation.py](src/training/alpha_estimation.py) for implemented strategies).
- `warmup_steps` sets the number of initial time steps that are fully forced ($\alpha=1$). They are added to `training.sequence_length`.

#### Parallel SSM training

Set `training.method=ssm_parallel` to train models with a linear recurrence and nonlinear readout. Here, warm-up is set by `training.warmup_steps`. For evaluation, trained models are reformulated as an autonomous shPLRNN.

#### Regularization

Regularizers are passed as a list in `training.regularization`. See [src/training/regularization.py](src/training/regularization.py) for available types and their arguments.

### 2.6 Data Format

Data for the code is expected to be a single trajectory in form of a $T \times N$ matrix (file format: `.npy`), where $T$ is the total number of time steps and $N$ is the data dimensionality. Multiple trajectories of equal length can be passed as an array of shape $S \times T \times N$, where $S$ is the number of trajectories. The path to the data has to be passed using the `data.path` argument. Use `data.eval_path` to evaluate on different data during training, and `data.observed_dims` to train on a subset of the dimensions (partial observations).

For $S \times T \times N$ data, evaluation uses the trajectory selected by `data.eval_traj_index` (default 0).

In case you have external inputs in addition to your observed time series, make sure they are in a $T \times K$ format (or $S \times T \times K$), where $K$ is the dimensionality of the external inputs. The path needs to be specified in the `data.externals_path` argument, and $K$ in `model.externals_dim` (`model.recurrent.externals_dim` for `ssm_parallel`). External inputs are linearly coupled to the latent dynamics through a learned $M \times K$ matrix $C$, where $M$ is the latent dimension.

The experiments in `paper_configs` use the following files in the folder `data`. The configs train on the first file of each pair (`train`); the evaluation scripts use the held-out second file (`eval`/`test`). Lorenz-63 and the neurophysiological recordings are evaluated on the training data.

| Dataset | Files | $T \times N$ |
|---|---|---|
| Lorenz-63 | `lorenz-63-dataset.npy` | 95,000 × 3 |
| Lorenz-96 | `Lorenz-96-dataset-{train,eval}.npy` | 100,001 × 6 |
| Bursting neuron | `bursting-neuron-dataset-{train,test}.npy` | 160,001 × 2 |
| Deng-Hines | `deng-hines-dataset-{train,test}.npy` | 250,000 × 3 |
| Neurophysiological recordings | `neurophysdata-dataset.npy` | 100,000 × 1 |

### 2.7 GPU support

The `device` argument accepts

- a GPU index, e.g. `device=0`
- a MIG instance, e.g. `device="5:1"` for instance 1 on GPU 5
- `cpu` to train without a GPU (e.g. for sequential GTF, not recommended for GTF-DEER)
- a list of at least two GPUs, e.g. `'device=[0,1,2,3]'`, to split sequences across GPUs. This requires `training.method=gtf_deer` and `training.deer.scan_backend=distributed`. A grid search then runs one job at a time on all listed GPUs.

Entries of `grid_search.device_assignments` follow the same format for single devices, and so does `--device` of `evaluate.py` (with comma-separated GPUs for distributed DEER). Training is in single precision unless `use_float64=true` is set.

Note: Matrix multiplications always run at JAX's `"highest"` precision, i.e. in full float32 instead of TF32 on NVIDIA GPUs. This is necessary for DEER to converge: with TF32 or lower matmul precision, rounding errors can keep the Newton iterations from converging. All entry points set this through [`configure_precision`](src/utils/precision.py), so it is not a config setting.

## Citation

If you find the repository and/or paper helpful for your own research, please cite [our work](https://openreview.net/forum?id=uhe6KW6jyO#discussion).

```
@inproceedings{
  hess2026parallelintime,
  title={Parallel-in-Time Training of Recurrent Neural Networks for Dynamical Systems Reconstruction},
  author={Florian Hess and Florian G{\"o}tz and Daniel Durstewitz},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
  url={https://openreview.net/forum?id=uhe6KW6jyO}
}
```

## Funding
This work was supported by individual grants Du 354/14-1 (project no. 437610067, within FOR-5159) and Du 354/15-1 (project no. 502196519) from the German Research Foundation (DFG). 

## License

This project is licensed under the [Apache License 2.0](LICENSE), with the following exception:

- [`src/solvers/deer.py`](src/solvers/deer.py) is adapted from [DEER](https://github.com/machine-discovery/deer) (Copyright (c) 2023, Machine Discovery Ltd) and [ELK](https://github.com/lindermanlab/elk) (Copyright (c) 2024, Linderman Lab), both licensed under the BSD 3-Clause License. Their license texts are in [`licenses/`](licenses/).
