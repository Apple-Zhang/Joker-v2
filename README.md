# Joker-v2

The official optimized implementation of [Joker: Joint Optimization Framework for Lightweight Kernel Machines](https://openreview.net/forum?id=hRWcT3AH7Y) (ICML 2025).

Joker-v2 retains Joker's unified kernel-machine objective and dual block-coordinate optimization framework, while adding GPU-co-designed exact kernel operators, a graphed DW-ADMM block solver, memory-efficient random Fourier features (RFF), and out-of-core RFF training for datasets that do not fit in GPU memory.

## Objective

Joker solves the regularized empirical-risk problem

```math
\min_{\theta}\frac12\langle\theta,\theta\rangle
+ c\sum_{i=1}^n\ell\!\left(y_i,\langle\theta,\varphi(x_i)\rangle\right),
```

where `c` is the penalty parameter, equivalent to `1/lambda` in the paper. Supported criteria are kernel ridge regression (`mse`), Huber regression (`huber`), squared-hinge SVM (`svm`), logistic regression (`log`), and epsilon-insensitive regression (`svr`).

For an exact kernel, the representer theorem gives

```math
\theta=\sum_{i=1}^n\alpha_i\varphi(x_i),
\qquad
\langle\theta,\varphi(x_j)\rangle=(K\alpha)_j,
\qquad K_{ij}=k(x_i,x_j).
```

For approximate training with RFF, `K` is approximated by `Psi Psi^T`, and the model maintains `theta = Psi^T alpha` directly. Joker-v2 uses dual block-coordinate descent: it selects a block, forms the corresponding block problem, solves it with DW-ADMM (or Cholesky for unconstrained KRR), and updates the global model state.

## Main optimizations

- **Unified Triton exact kernels:** Split-N tensor-core matvecs for RBF, Matérn-1/2, Student-t, and ArcCos orders 0/1, with FP32 accumulation and numerically guarded epilogues. Exact Laplace kernels retain the KeOps path.
- **Graphed DW-ADMM:** cached CUDA Graph windows, warm-started Jacobi-PCG, objective-gap certificates, and feasible best-so-far iterates. Returned dual variables have zero box violation.
- **Single-pass chunked RFF:** projection, cross-term, block Gram matrix, and feature caching share one pass. The parameter update reuses the cache instead of recomputing the projection.
- **Safe mixed precision:** FP32 master states and accumulation; BF16 is applied to bounded post-cosine features for RFF Gram/cache operations. Laplace/Cauchy projections use strict FP32 by default to avoid phase errors.
- **Out-of-core execution:** automatic in-core detection, two pinned staging buffers, two GPU buffers, asynchronous H2D prefetch, and streamed prediction/objective evaluation.
- **High-precision compatibility:** explicit FP64, dense-kernel, eager-solver, and legacy KKT options remain available for verification.

## Measured results

All results below were measured on an NVIDIA RTX 4090 with 128 SMs and 24 GB VRAM, using PyTorch 2.12.1 and Triton 3.7.0. Timing includes JIT or graph capture where stated; numbers are measurements rather than projections.

### Kernel and block-solver speedups

| Workload | Previous implementation | Joker-v2 | Speedup |
| --- | ---: | ---: | ---: |
| Exact RBF cross-term, `N=510000, d=90, b=2048` | 256.75 ms, KeOps FP32 | **1.892864 ms**, Triton BF16 | **135.6×** |
| DW-ADMM, `b=2048, m=1, lambda=2^-7` | 2,173 ms, legacy closure | **2.500505 ms**, compiled PCG + CUDA Graph | **869.2×** |
| DW-ADMM, `b=2048, m=10` | 6.406820 ms, unfused graph | **3.226466 ms**, compiled graph | **2.0×** |

The DW-ADMM microbenchmark uses `cg_steps=8` and `window=4`. The production outer-loop default is `cg_steps=10`, which was fastest on the complete MSD Huber task.

### Exact MSD, 10,000 outer steps

Configuration: `463,715 x 90` training samples, RBF kernel, `c=1`, `b=2048`, seed 42, and Huber `delta=1.5`. Total time starts after data preparation and includes initialization, shuffling, JIT/graph capture, training, final prediction, and primal/dual evaluation.

| Model | Total time | Training time / outer step | Test relative error | Peak reserved VRAM | Box violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| KRR | **39.045993 s** | 3.862938 ms | 0.004482216530 | 0.836 GiB | 0.0 |
| Huber | **41.834204 s** | 4.143603 ms | 0.004497631814 | 0.877 GiB | 0.0 |

The earlier 35–36 minute MSD reference was measured on an RTX 3080 and is historical context rather than a controlled same-GPU comparison.

### Out-of-core CIFAR-5M RFF

Configuration: squared-hinge SVM, Laplace kernel, `c=8`, `M=100000`, `b=2048`, 10-class one-versus-rest, 15,000 outer steps, and seed 42.

| Metric | Result |
| --- | ---: |
| End-to-end time after data preparation | **1,125.861694 s** |
| Training time excluding periodic validation | **763.391855 s** |
| Training time / outer step | **50.892790 ms** |
| Test accuracy | **73.158724891%** |
| Peak reserved VRAM | **3.238281 GiB** |
| Exposed async H2D wait | **0.019104%** of steady-state wall time |
| Box violation | **0.0** |

The input matrices occupy approximately 57.25 GiB on CPU. Training, prediction, and final primal/dual evaluation completed without CUDA OOM. The reported data-preparation run reached 60.76 GiB peak host RAM; data-preparation time is excluded from the end-to-end time above. In the same-process 25-step comparison, synchronous prefetch took 58.064248 ms/step and asynchronous double buffering took 52.788182 ms/step.

See the [full Exact/DW-ADMM report](reports/FINAL_REPORT.md) and [CIFAR-5M out-of-core report](reports/CIFAR5M_REPORT.md) for numerical references, ablations, profiler breakdowns, and additional regression results.

## Installation

Requirements include Python 3.10 or later, [uv](https://docs.astral.sh/uv/), and a CUDA-capable GPU for the optimized GPU paths.

```bash
git clone https://github.com/Apple-Zhang/Joker-v2.git
cd Joker-v2
uv sync
```

The project configuration selects PyTorch with CUDA 12.6 and Triton 3.7. CPU-only execution is available for compatible dense/FP64 paths.

## Data configuration

Set `DATA_DIR` in `src/static_config.py` to the parent directory of your datasets:

```python
DATA_DIR = "/path/to/datasets"
```

Dataset filenames and array keys are defined in `src/task/task.py`. For example, MSD expects:

```text
${DATA_DIR}/YP-MSD/msd_train.npz
${DATA_DIR}/YP-MSD/msd_test.npz
```

Both files contain arrays named `X` and `Y`. Other supported dataset choices are `susy`, `higgs`, `houseelec`, and `cifar5m`.

## Usage

Run the main experiment driver from the repository root. Use `--help` to inspect all options:

```bash
uv run python src/experiments.py --help
```

### Exact MSD kernel ridge regression

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/experiments.py \
  --dataset msd --criterion mse --c 1 --kernel rbf --n_rff -1 \
  --blksz 2048 --data_blksz 2048 --max_iter 10000 \
  --verbose_freq 0 --precision-schedule bf16 --seed 42 \
  --output reports/msd_krr.json
```

### Exact MSD Huber regression

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/experiments.py \
  --dataset msd --criterion huber --delta_huber 1.5 --c 1 \
  --kernel rbf --n_rff -1 --blksz 2048 --data_blksz 2048 \
  --max_iter 10000 --verbose_freq 0 --precision-schedule bf16 \
  --seed 42 --output reports/msd_huber.json
```

### SUSY with Laplace RFF

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/experiments.py \
  --dataset susy --criterion svm --c 4 --kernel lap --n_rff 100000 \
  --blksz 2048 --data_blksz 2048 --max_iter 2000 --admm_iter 5 \
  --verbose_freq 500 --seed 42 --output reports/susy_svm_lap.json
```

### Interactive SUSY from-scratch notebook

`notebooks/susy_from_scratch_demo.ipynb` trains SUSY from a zero-dual initialization and logs reproducibility settings (package and driver versions, CPU/GPU specs, Git commit and dirty state, seeds and precision flags), plots training curves and ROC/confusion-matrix diagnostics, reports full-test metrics, and optionally repeats training from the same seed to verify reproducibility. A pre-executed version is included with outputs.

```bash
uv sync --group notebook
uv run --group notebook python -m ipykernel install --user \
  --name joker-v2 --display-name "Python (joker-v2)"
uv run --group notebook jupyter lab notebooks/susy_from_scratch_demo.ipynb
```

Select the `Python (joker-v2)` kernel. Set `DEVICE_REQUEST` in the first code cell or export `JOKER_GPU=<index>` to pin a specific GPU (default: `auto`).

### Out-of-core CIFAR-5M

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/experiments.py \
  --dataset cifar5m --criterion svm --c 8 --kernel lap --n_rff 100000 \
  --blksz 2048 --data_blksz 2048 --eval_blksz 4096 --max_iter 15000 \
  --verbose_freq 1000 --validate-during-fit --final-primal-dual \
  --incore auto --prefetch-mode async --m-chunk 16384 \
  --psi-cache-cap-mib 1024 --rff-projection-precision fp32 --seed 42 \
  --output reports/cifar5m_svm_lap_rff100k_15000.json
```

For RFF training with `InexactJoker`, `--incore auto` keeps small datasets on the GPU and leaves oversized inputs on CPU. `--prefetch-mode sync` provides a synchronous comparison path. If the configured RFF cache exceeds `--psi-cache-cap-mib`, the implementation falls back to chunked recomputation.

### FP64 verification

The optimized FP32/mixed-precision path is the default. For high-precision theory verification, select the explicit legacy-compatible configuration:

```bash
CUDA_VISIBLE_DEVICES=0 uv run python src/experiments.py \
  --dataset msd --criterion huber --delta_huber 1.5 --c 1 \
  --kernel rbf --n_rff -1 --blksz 512 --max_iter 100 \
  --dtype float64 --kernel-backend dense --stop-mode kkt --rbound 1e8 \
  --no-use-graph --no-compile-pcg --verbose_freq 0
```

### Useful options

| Option | Purpose |
| --- | --- |
| `--n_rff -1` / `--n_rff M` | Exact kernel / M-dimensional RFF |
| `--n_fastfood M` | Use Fastfood features instead of RFF |
| `--kernel-backend auto` | Select the optimized eligible backend automatically |
| `--storage-dtype bf16` | BF16 storage for the Flash exact backend |
| `--precision-schedule bf16_tf32` | BF16 for 85% of steps, then TF32 |
| `--cg-steps 10` | Warm-started PCG steps per ADMM iteration |
| `--window 4` | ADMM iterations captured in each CUDA Graph window |
| `--collect-stats` | Enable additional solver statistics and associated synchronization |

## Reproduce microbenchmarks

```bash
# Exact RBF cross-term
uv run python benchmarks/bench_kernels.py \
  --kernel rbf --n 510000 --d 90 --b 2048 --dtype bf16

# Graphed DW-ADMM
uv run python benchmarks/bench_dwadmm.py \
  --b 2048 --m 1 --cg-steps 8 --window 4 --compile-pcg

# RFF numerical checks against FP64 references
uv run python benchmarks/check_rff_accuracy.py --kernel lap
```

## Tests

```bash
uv run pytest -q
```

The current suite covers exact-kernel numerical references, DW-ADMM correctness and graph replay, RFF accuracy, out-of-core prefetching, streaming evaluation, and CLI compatibility. The final RTX 4090 run completed with **80 passed**.

## Citation

If you find this repository useful, please cite the original Joker paper:

```bibtex
@inproceedings{zhang2025joker,
  title={Joker: Joint Optimization Framework for Lightweight Kernel Machines},
  author={Junhong Zhang and Zhihui Lai},
  booktitle={Forty-second International Conference on Machine Learning},
  year={2025},
  url={https://openreview.net/forum?id=hRWcT3AH7Y}
}
```
