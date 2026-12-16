# Joker-v2 实测验收报告

## 环境与最终版本

- 项目：`/home/junhong/code/joker/joker-v2`
- 最终代码 commit：`c84013515423cd23ed4251614da7e24eae1e4476`
- GPU：物理 GPU 5，NVIDIA GeForce RTX 4090，128 SMs，24 GB
- PyTorch：`2.12.1+cu126`
- Triton：`3.7.0`
- Nsight Systems：`2023.4.4.54`
- MSD：训练 `463715×90`，测试 `51630×90`
- 正式参数：`C=1`、RBF、`gamma=0.005476397927850485`、`b=2048`、10,000 outer steps、seed 42
- 总时间边界：数据就绪后开始，包含初始化、洗牌、JIT、Graph capture、训练、最终预测与目标计算；NPZ 读取和标准化另报。

原始 Huber 配置在 `joker-paper/src/.server_log/run_msd.cuda2.log:8` 中确认为 `Huber(c=1.0, delta=1.5)`，该日志旧误差为 `0.004548288760202157`。正式 Huber 验收使用 `delta=1.5`。

## Definition of Done

| 指标 | 硬目标 | Stretch | 最终实测 | 结果 |
| --- | ---: | ---: | ---: | --- |
| Exact RBF cross-term，BF16 | ≤2.6 ms | ≤2.1 ms | **1.892864 ms** | 达到 stretch |
| DW-ADMM，`b=2048,m=1,lam=2^-7` | ≤3.5 ms | ≤1.5 ms | **2.500505 ms** | 硬目标通过 |
| MSD KRR，10,000 步到最终评估 | ≤90 s | ≤60 s | **39.045993 s** | 达到 stretch |
| MSD Huber，10,000 步到最终评估 | ≤90 s | ≤60 s | **41.834204 s** | 达到 stretch |
| KRR test relative error | ≤4.487e-3 | — | **0.004482216530** | 通过 |
| Huber test relative error | ≤4.506e-3 | — | **0.004497631814** | 通过 |
| Peak GPU memory reserved | <1.5 GB | <1.0 GB | KRR **0.836 GiB**；Huber **0.877 GiB** | 达到 stretch |
| 返回 alpha 盒约束违反量 | 0.0 | — | KRR/Huber 均 **0.0** | 通过 |

任务给出的旧 RBF 基线为 `256.75 ms`，相对最终 `1.892864 ms` 为约 `135.6×`。本机重新测得 KeOps FP32 为 `316.561401 ms`。旧 DW-ADMM 基线 `2173 ms` 相对 `2.500505 ms` 为约 `869.2×`。

## 最终实现

- `src/kernels/triton_dot.py`：单一 Split-N Triton MMA kernel，编译期分派 RBF、Matérn-1/2、Student-t、ArcCos-0/1；`BLOCK_D=32` 静态展开，FP32 累加，RBF 非正指数保护、距离非负保护、ArcCos 余弦与零范数保护。
- `src/kernels/flash.py`：连续物理洗牌数据、预分配 partial/output/state buffer、自动 split、双向块 matvec、FP32 dense `K_BB`、TF32/FP32 precision switch。
- `src/optim/admm.py`：直接 RHS、稠密 `K_blk+extra_diag`、KRR Cholesky、二次对偶单 QP、GPU branchless 接受、严格可行返回值、默认关闭统计同步。
- `src/optim/superadmm_qp.py`：修正后的 `pcg_single`、eager `eps_cert`、legacy KKT、可行 best-so-far、缓存 `GraphedDWADMM`、Inductor PCG 融合、尾块 Cholesky-DWADMM。
- `src/joker.py`：无热路径计时同步的 DBCD、四段 profiler 标签、Exact/RFF/Fastfood 模型、最终 primal/dual 和可行性评估。
- Laplace 保持 KeOps L1 精确路径；RFF/Fastfood 均有功能回归测试。

## MSD 正式结果

| 模型 | 总时间 s | fit s | ms/outer | Test rel err | Primal | Dual | Gap | Reserved bytes | Box violation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KRR | 39.045993 | 38.629378 | 3.862938 | 0.004482216530 | 139043.218750 | 138869.828125 | 173.390625 | 897581056 | 0.0 |
| Huber δ=1.5 | 41.834204 | 41.436026 | 4.143603 | 0.004497631814 | 128350.117188 | 128234.007813 | 116.109375 | 941621248 | 0.0 |

其他数据：

- KRR：`mse-raw=78.9506759644`，allocated peak `743394816 B`，数据准备 `22.016127 s`。
- Huber：allocated peak `777295360 B`，数据准备 `14.313667 s`。
- 两者 `alpha_finite=true`，最终 `n_sv=463715`。

正式命令：

```bash
CUDA_VISIBLE_DEVICES=5 uv run python src/experiments.py \
  --dataset msd --criterion mse --c 1 --kernel rbf --n_rff -1 \
  --blksz 2048 --data_blksz 2048 --max_iter 10000 --verbose_freq 0 \
  --precision-schedule bf16 --seed 42 --output reports/msd_krr_final.json

CUDA_VISIBLE_DEVICES=5 uv run python src/experiments.py \
  --dataset msd --criterion huber --delta_huber 1.5 --c 1 --kernel rbf --n_rff -1 \
  --blksz 2048 --data_blksz 2048 --max_iter 10000 --verbose_freq 0 \
  --precision-schedule bf16 --seed 42 --output reports/msd_huber_final.json
```

原始输出：`reports/msd_krr_final.log`、`reports/msd_huber_final.log`。

## 核函数数值与性能

### 真实 MSD 标准化切片的 FP64 golden 对照

| Kernel | Variant | Rel L2 | Finite |
| --- | --- | ---: | --- |
| RBF | BF16 | 1.639724402e-4 | 是 |
| RBF | TF32 | 1.443138455e-4 | 是 |
| RBF | strict FP32 | 1.252367108e-7 | 是 |
| Matérn-1/2 | BF16 | 5.359668160e-5 | 是 |
| Matérn-1/2 | TF32 | 9.356303644e-5 | 是 |
| Matérn-1/2 | strict FP32 | 7.985231960e-7 | 是 |
| Student-t | BF16 | 1.096685095e-4 | 是 |
| Student-t | TF32 | 1.092631552e-4 | 是 |
| Student-t | strict FP32 | 1.074313014e-7 | 是 |
| ArcCos-0 | BF16 | 7.998276173e-4 | 是 |
| ArcCos-0 | TF32 | 1.303813717e-3 | 是 |
| ArcCos-0 | strict FP32 | 1.194151014e-5 | 是 |
| ArcCos-1 | BF16 | 4.448909353e-4 | 是 |
| ArcCos-1 | TF32 | 3.359969891e-4 | 是 |
| ArcCos-1 | strict FP32 | 1.336177639e-7 | 是 |
| Laplace | KeOps FP32 | 2.449661087e-7 | 是 |

Matérn BF16 在真实 MSD 切片上低于 `1e-2`，因此保留 BF16 默认。Student-t 的 KeOps 与 dense 路径统一为 `1/(1+gamma*dist²)`；KeOps 常数显式放在 GPU，full-size 峰值从错误 fallback 的 `12.7 GB` 修正为 `186598912 B`。

原始输出：`reports/msd_kernel_accuracy.json`。

### 微基准中位延迟

Full-size 为 `N=510000,d=90,b=2048`；ArcCos dense 对照使用 `N=8192,b=512` 代表性切片。

| Kernel | Flash BF16 ms | KeOps FP32 / dense ms | 备注 |
| --- | ---: | ---: | --- |
| RBF | **1.892864** | 316.561401 KeOps | full-size |
| Matérn-1/2 | **2.145280** | 274.913269 KeOps | full-size |
| Student-t | **1.984000** | 268.697083 KeOps | full-size |
| ArcCos-0 | **1.934336** | — | full-size |
| ArcCos-0 | **0.141312** | 0.399872 dense | 代表性切片 |
| ArcCos-1 | **2.897920** | — | full-size |
| Laplace | KeOps 路径 | **207.970306** KeOps | full-size |

所有表中 Flash kernel 均为 `n_spills=0`。RBF 默认自动 split 在 `b=2048` 时取 16。

### Hoist A/B

| 版本 | nsys kernel median | Registers | Spills | 决定 |
| --- | ---: | ---: | ---: | --- |
| 非 hoist | **1.653023 ms** | 88 | 0 | 保留 |
| hoist | **2.184978 ms** | 128 | 0 | 删除实现 |

## DW-ADMM 微基准

`b=2048,m=1,lam=0.0078125`：

- `Qdiag mean = 1.0078125`，确认包含 `diag(K)`。
- 高精度 Cholesky 参考：12 iterations，`f_ref=-5934.319336`。
- 编译 PCG + Graph，`cg_steps=8,window=4`：**median 2.500505 ms**，min `2.466509 ms`，max `2.583741 ms`。
- 12 sweeps，`true_eps=3.291237e-7`，capture `4.893411 s`。
- `m=10`：编译 Graph **3.226466 ms**；未融合 Graph 对照 `6.406820 ms`。

原始输出：`reports/dwadmm_b2048_cg8_compile_gpu5.json`、`reports/dwadmm_b2048_m10_compile.json`。

## MSD Huber 消融

正式原始配置 `delta=1.5`。

### Precision schedule

| 配置 | 总时间 s | Test rel err | Reserved bytes |
| --- | ---: | ---: | ---: |
| 纯 BF16，cg=8 | **38.610091** | **0.004497537176** | 941621248 |
| 85% BF16 + 15% TF32，cg=8 | 41.274149 | 0.004500246116 | 1124073472 |

两者都优于 `4.506e-3`；纯 BF16 更快且误差略低，保持默认。

### `cg_steps`，相同每 1000 步验证 checkpoint

Time-to-target 是首次达到 `rel_err≤0.004506` 的 checkpoint；`train_time` 排除了验证开销。表内总时间和 fit 时间包含 checkpoints 验证。

| cg_steps | 首次达标 iter | train_time 到达标 s | 总时间 s | fit s | 最终 rel err |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 2000 | 15.562896 | 63.438113 | 63.091633 | 0.004497056877 |
| 6 | 2000 | 11.440857 | 44.630751 | 44.284120 | 0.004497205118 |
| 10 | 2000 | **11.291188** | **38.179665** | **37.810308** | 0.004497631814 |

`cg_steps=10` 在真实外层任务上最优，保留为默认；`cg_steps=8` 在独立 inner 微基准上最优。

## 25 步稳态 profiler

配置：Huber `delta=1.5`、`cg_steps=10`，先 warmup 10 步，再抓 25 步。CUDA events 包围完整组件区间，因此包含 CUDA Graph 和 Triton 子 kernel。

Torch profiler wall：`7.056846 ms/step`。

| 组件 | 均值 ms | 中位数 ms | labeled GPU % | wall % |
| --- | ---: | ---: | ---: | ---: |
| `1_BACKEND_K_BB` | 0.120960 | 0.088416 | 1.7661 | 1.7141 |
| `2_BACKEND_CROSS_TERM` | 0.026337 | 0.010720 | 0.3845 | 0.3732 |
| `3_DWADMM_TOTAL` | 5.061311 | 5.032032 | 73.8989 | 71.7220 |
| `4_BACKEND_STATE_UPDATE` | 1.640361 | 1.639872 | 23.9505 | 23.2450 |
| Unlabeled outer/averaging | 0.207877 | — | — | 2.9457 |

最终 nsys `STEADY_STATE_25` 区间：`142.554568 ms`，即 `5.702183 ms/step`。

| 稳态 API/复制 | 次数 | 含义 |
| --- | ---: | --- |
| `cudaGraphLaunch` | 47 | 47 个 ADMM windows |
| D2H memcpy | 47，总计 47 bytes | 每窗口一个 certificate early-stop bool |
| `cudaStreamSynchronize` | 47 | 与上述 certificate 检查一一对应 |
| D2D memcpy | 441 | 静态 Graph buffer 等设备复制 |
| `cudaDeviceSynchronize` | 1 | 区间结束同步 |

未发现额外热路径 `.item()` 同步。原始数据：`reports/msd_huber_final_torch_profile.json`、`reports/msd_huber_final_nsys_analysis.json`。

## 自动化测试

最终完整命令：

```bash
CUDA_VISIBLE_DEVICES=0 uv run pytest -q
```

结果：**62 passed**。

覆盖五种核与 ArcCos 两个 order 的合成/MSD FP64 对照、范围与零范数、`Qdiag`、RHS 代数、KRR Cholesky、Huber/L2-SVC 严格可行性、tail routing、eager/Graph 一致性、`pcg_single.check_every`、alpha=8 clustered 压力、生产编译 Graph 1,000 次 replay 显存稳定、RFF/Fastfood、SVR KKT fallback、CLI 和 validation。

## SUSY 分类功能回归

以下实测均使用 `n_rff=100000`；SVM 使用 `admm_iter=5`，Logistic 使用 `sub=5`。参考值来自任务描述，配置差异按表中原样呈现。

| 设置 | BCD | 参考 F1/AUC/ACC | Joker-v2 F1/AUC/ACC | 总时间 s |
| --- | ---: | --- | --- | ---: |
| SVM+Laplace C=1 | 1000 | 77.3 / 83.8 / 75.6 | 75.8400 / 85.5274 / 78.6158 | 36.4001 |
| SVM+RBF C=1 | 1000 | ~75.6 / ~80.5–80.8 / ~73.0–73.2 | 75.7686 / 85.6685 / 78.7438 | 28.7296 |
| SVM+Laplace C=4 | 2000 | 77.6 / 84.3 / 76.0 | 72.7467 / 84.0883 / 77.4168 | 60.6654 |
| Log+Laplace C=1,sub=5 | 1000 | 76.2–76.4 / 82.6–82.9 / 74.4–74.7 | 76.1367 / 87.0095 / 79.8602 | 141.9653 |

所有四组均 `alpha_finite=true`、`box_violation=0.0`。Fastfood 通过确定性、形状和数值有限性单元测试。

## 提交记录

```text
c840135 Add end-to-end benchmarks and profiling
0f09412 Add certificated graphed DW-ADMM solver
a69d0d9 Fix outer QP algebra and fast paths
07a1b5a Add unified Triton exact kernel backend
54b6f1a Build Joker-v2 reference foundation
```
