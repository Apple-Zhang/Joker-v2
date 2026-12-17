# Joker-v2 CIFAR-5M Out-of-Core RFF 验收报告

## 环境与代码

- GPU：NVIDIA GeForce RTX 4090，128 SMs，24 GB。
- 正式训练：物理 GPU 7；独立 nsys / torch profiler 补采：物理 GPU 4。
- PyTorch：`2.12.1+cu126`；Nsight Systems：`2023.4.4.54`。
- 最终训练代码 commit：`6a15379a43a6dab95163d5967970a801128c6efb`。
- 数据：`X_train=(4001792,3072)`、`X_test=(1000448,3072)`，10 类 OvR。
- 正式配置：SVM squared hinge、`C=8`、Laplace、`M=100000`、`b=2048`、15,000 outer steps、seed 42、`gamma=0.00016259055701084435`。
- 计时边界：`total_s` 从数据就绪后开始，包含初始化、Graph capture、训练、周期验证、最终预测和最终 primal/dual；NPZ 数据准备另报。

## DoD 结果

| 指标 | 目标 | 实测 | 结果 |
| --- | ---: | ---: | --- |
| 完整训练 / predict / final primal-dual | Zero OOM | 15,000 步及全部评估完成 | 通过 |
| 正式运行 peak reserved | `<=4.5 GiB` | `3,477,078,016 B = 3.238281 GiB` | 通过 |
| profiler 含完整评估 peak reserved | `<=4.5 GiB` | `3,758,096,384 B = 3.500000 GiB` | 通过 |
| async 暴露 H2D wait | `<=5%` | `0.019104%`（干净 nsys 运行） | 通过 |
| CIFAR-5M accuracy | 约 `73–74.5%` | **`73.1587249%`** | 通过 |
| `alpha_finite` | true | true | 通过 |
| `box_violation` | 0 | `0.0` | 通过 |
| 自动化测试 | 原 62 项及新增测试 | **77 passed** | 通过 |

最终 primal objective：`26,486,002.0`；dual objective：`24,542,046.0`；gap：`1,943,956.0`。

## 实现

- `src/data/prefetch.py`：两个 pinned staging buffer 与两个 GPU buffer；后台线程只做 CPU 拷贝/index-select，主线程管理 copy stream、H2D event、compute wait 和 buffer 生命周期。支持连续块、任意索引、尾块、sync/async 和嵌套训练/验证预取。
- `src/joker.py`：InexactJoker 默认 `incore="auto"`；小标签常驻 GPU；训练块顺序沿用原 `random_pick()` RNG；流式 predict、validation 和 primal/dual。
- `src/kernels/rff.py`：FP32 W/bias/phase/cos/theta；单遍 chunk 中完成投影、cross、BF16 cache 和 FP32 输出的 BF16 KBB GEMM；solver 后直接使用 cache 更新 FP32 theta，不重算投影。cache 超限支持重算回退。
- `src/kernels/kernel.py`：Laplace Cauchy W 显式保存为 FP32 属性，保持原采样顺序。
- `src/task/task.py`：CIFAR 预分配 FP32 CPU 张量，逐 NPZ 分片直接转换写入；标准化保持原地操作。
- Exact、FP64 和 Fastfood 兼容路径保留；DW-ADMM 算法配置未改。

## Cauchy/Laplace 数值验收

真实 CIFAR slice：`b=2048, M=100000, d=3072, m=10`，FP64 逐 chunk golden reference，BF16 KBB/cache。测得最大相位绝对值 `84716.2640196`。

| 投影精度 | KBB Rel L2 | Cross Rel L2 | Theta update Rel L2 | 最后一 chunk cos Rel L2 | `<1e-3` |
| --- | ---: | ---: | ---: | ---: | --- |
| strict FP32 | `7.7926440e-5` | `7.1588060e-5` | `3.9468014e-5` | `5.6472454e-5` | 全部通过 |
| TF32 | `1.2234873e-4` | **`1.3755824e-2`** | `2.0449922e-4` | `1.8614242e-2` | Cross 不通过 |

因此 Laplace/Cauchy 默认保持 strict FP32 投影。BF16 仅用于有界 cos 之后的 KBB/cache GEMM，W、输入块、相位和 cos 均不做 BF16 截断。

原始结果：`reports/cifar_rff_accuracy.json`、`reports/cifar_rff_accuracy.log`。

## 25 步稳态 sync/async

相同进程、相同数据、seed 和块调度，warmup 10 步、测量 25 步：

| 模式 | ms/outer-step | H2D wait / step | H2D wait 占 wall | RFF forward | DW-ADMM m=10 | theta update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sync | `58.064248 ms` | `3.455053 ms` | `5.950396%` | `41.240196 ms` | `8.703640 ms` | `1.364968 ms` |
| async | `52.788182 ms` | `0.010199 ms` | **`0.019321%`** | `41.836653 ms` | `8.421097 ms` | `1.300241 ms` |

独立 async nsys 复测：`51.866622 ms/step`，H2D wait `0.009908 ms/step = 0.019104%`，H2D copy event 均值 `3.782077 ms`，CPU staging stall `0.0 s`。

独立 torch profiler（含 GPU activities）：

| 部分 | GPU 均值 | 占 wall |
| --- | ---: | ---: |
| RFF forward（KBB + cross） | `39.940389 ms` | `74.6676%` |
| DW-ADMM m=10 | `10.854322 ms` | `20.2919%` |
| theta/state update | `1.130108 ms` | `2.1127%` |
| H2D exposed wait | `0.011213 ms` | `0.020962%` |
| 其余 outer/averaging | `1.554872 ms` | `2.9070%` |
| 合计 | `53.490903 ms` | `100%` |

原始结果：
- sync/async：`reports/cifar_rff_profile.json`。
- 独立 nsys：`reports/cifar_rff_async_clean_profile.json`。
- 独立 torch：`reports/cifar_rff_async_torch_profile.json`、`reports/cifar_rff_async_torch_trace.json`。

## nsys 时间线

干净 async `CIFAR_RFF_ASYNC_25` 区间：`1,296,688,415 ns`。

- H2D：25 次、独立 stream 13，共 `629,145,600 B`，即每步一个 `2048×3072 FP32 = 24 MiB` 块。
- H2D memcpy 总时长：`91,325,458 ns`；与计算 kernel 区间交集 `58,239,666 ns`，区间重叠率 `63.771556%`。
- compute-stream 等待事件测得的实际暴露等待为 `0.019104%`；未出现 `cudaEventSynchronize`，CPU staging stall 为 0。
- `cudaStreamWaitEvent` 50 次，对应 compute 等 H2D 与 copy stream 等旧块计算完成。
- 102 次 GraphLaunch、102 次 1-byte D2H 和 102 次 StreamSynchronize 一一对应，均为 DW-ADMM certificate 停止检查。
- 区间结束另有 1 次 DeviceSynchronize。

区间重叠率与实际暴露等待分别报告，不把 memcpy/API 时长当作 stall。

原始数据：`reports/cifar_rff_async_clean.nsys-rep`、`reports/cifar_rff_async_clean.sqlite`、`reports/cifar_rff_async_clean_nsys_analysis.json`、`reports/cifar_rff_async_clean_nsys_analysis.log`。

第一次联合 nsys+torch 采集出现 CUPTI 多订阅冲突，nsys 导出失败；随后已按上述两个独立进程补采成功。联合运行自身的 CUDA-event 计时和完整评估 JSON 已完成并保留。

## 完整 15,000 步实测

投影来自 25 步 async 与一次完整评估：

- projected train：`791.822732 s`。
- 单次全量测试预测：`16.865857 s`；单次全量训练 primal/dual：`67.664322 s`。
- 含 15 次周期验证的 projected total：`1129.340762 s`。

正式实测：

| 指标 | 实测 |
| --- | ---: |
| `total_s`（数据就绪后） | **`1125.861694 s`** |
| 与投影差 | `-3.479068 s (-0.3081%)` |
| fit wall | `1024.060098 s` |
| train time（扣除周期验证） | `763.391855 s = 50.892790 ms/outer` |
| model `init_s` | `16.173561 s` |
| 最终预测、目标、可行性检查 | `85.628020 s` |
| peak allocated / reserved | `3.085470 / 3.238281 GiB` |
| accuracy | **`73.158724891%`** |
| `incore_actual` / projection / cache | `false / fp32 / enabled` |

### 收敛记录

| Iter | Accuracy (%) | Validation loss | Train time (s) |
| ---: | ---: | ---: | ---: |
| 1000 | 64.7781 | 1.231382 | 55.404598 |
| 2000 | 65.9578 | 1.158513 | 105.375537 |
| 3000 | 69.4825 | 0.988488 | 158.304183 |
| 4000 | 68.3827 | 1.027274 | 209.087776 |
| 5000 | 69.4173 | 0.979704 | 258.454907 |
| 6000 | 70.7461 | 0.930842 | 308.041345 |
| 7000 | 71.5537 | 0.902366 | 357.500053 |
| 8000 | 71.9035 | 0.885578 | 407.251174 |
| 9000 | 72.5034 | 0.868199 | 460.616836 |
| 10000 | 72.7603 | 0.860428 | 510.875559 |
| 11000 | 72.9520 | 0.851103 | 561.294973 |
| 12000 | 72.8991 | 0.853048 | 611.497585 |
| 13000 | 73.2961 | 0.845854 | 661.835578 |
| 14000 | 73.3809 | 0.842667 | 712.761447 |
| 15000 | 73.1587 | 0.845901 | 763.391855 |

所有 checkpoint 均 `finite=1`；最终 `alpha_finite=true`、盒违反为 0。

原始结果：`reports/cifar5m_svm_lap_rff100k_15000.json`、`reports/cifar5m_svm_lap_rff100k_15000.log`、`reports/cifar_rff_full_projection.json`。

## 数据准备

正式运行与另一项 profiler 数据加载并发，`data_prep_s=827.066409 s`：

- 分片解压、转换与写入：`766.557077 s`。
- 原地标准化：`57.175468 s`。
- OvR target transform：`0.127882 s`。
- 进程 peak RSS：`65,239,740,416 B = 60.759243 GiB`。

单独 profiler 的数据准备为 `268.069045 s`，说明 I/O/并发状态对准备时间影响显著。数据准备不计入上述 `total_s`。若把正式数据准备也计入，总 wall 为 `1952.928103 s`。

## 测试与回归

最终命令：`CUDA_VISIBLE_DEVICES=4 uv run pytest -q`，结果 **77 passed**。

覆盖：500 步连续/随机索引预取、尾块、sync/async、严格数值一致性、线程清理、RFF FP64 golden、cache-cap 回退、m=10 Graph、auto incore、流式 predict/primal-dual、训练中 validation、CIFAR 分片加载，以及原有 Exact、DW-ADMM、Graph 1,000 次 replay 和 Fastfood 测试。

### MSD Exact 正式回归

| 模型 | 原 total_s | 新 total_s | 新 rel_err | 新 reserved | 盒违反 |
| --- | ---: | ---: | ---: | ---: | ---: |
| KRR | `39.045993` | `36.298484` | `0.004482216530` | `897,581,056 B` | `0.0` |
| Huber | `41.834204` | `40.660111` | `0.004497631814` | `941,621,248 B` | `0.0` |

两项 primal/dual 与原正式结果一致。

### SUSY RFF 回归

| 配置 | 原 F1/AUC/ACC | 新 F1/AUC/ACC | 新 total_s | 新 reserved |
| --- | --- | --- | ---: | ---: |
| SVM+Laplace C=4, 2000 | `72.7467 / 84.0883 / 77.4168` | `72.7558 / 84.0728 / 77.4012` | `59.862551` | `910,163,968 B` |
| SVM+RBF C=1, 1000 | `75.7686 / 85.6685 / 78.7438` | `75.8020 / 85.6403 / 78.6674` | `31.699433` | `889,192,448 B` |

两项均 `alpha_finite=true`、`box_violation=0.0`。Laplace 旧 reserved 为 `2,690,646,016 B`，新路径为 `910,163,968 B`。

原始回归 JSON 位于 `reports/msd_*_rff_regression_gpu4.json` 和 `reports/susy_*_rff_regression.json`。

## 复现命令

真实精度：

```bash
CUDA_VISIBLE_DEVICES=7 uv run python benchmarks/check_rff_accuracy.py \
  --kernel lap --rows 2048 --n-features 100000 --m-chunk 16384 --n-target 10 \
  --output reports/cifar_rff_accuracy.json
```

独立 async nsys：

```bash
CUDA_VISIBLE_DEVICES=4 /usr/local/cuda/bin/nsys profile \
  -t cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
  -o reports/cifar_rff_async_clean \
  uv run python benchmarks/profile_rff.py --mode async --warmup 10 --steps 25 \
  --output reports/cifar_rff_async_clean_profile.json
/usr/local/cuda/bin/nsys export --type sqlite --force-overwrite=true \
  -o reports/cifar_rff_async_clean.sqlite reports/cifar_rff_async_clean.nsys-rep
uv run python benchmarks/analyze_nsys.py reports/cifar_rff_async_clean.sqlite \
  --range CIFAR_RFF_ASYNC_25 \
  --output reports/cifar_rff_async_clean_nsys_analysis.json
```

独立 torch profiler：

```bash
CUDA_VISIBLE_DEVICES=4 uv run python benchmarks/profile_rff.py \
  --mode async --warmup 10 --steps 25 --torch-profile --trace-dir reports \
  --output reports/cifar_rff_async_torch_profile.json
```

完整训练：

```bash
CUDA_VISIBLE_DEVICES=7 uv run python src/experiments.py \
  --dataset cifar5m --criterion svm --c 8 --kernel lap --n_rff 100000 \
  --blksz 2048 --data_blksz 2048 --eval_blksz 4096 --max_iter 15000 \
  --verbose_freq 1000 --validate-during-fit --final-primal-dual \
  --incore auto --prefetch-mode async --m-chunk 16384 \
  --psi-cache-cap-mib 1024 --rff-projection-precision fp32 --seed 42 \
  --output reports/cifar5m_svm_lap_rff100k_15000.json
```

主要提交：`6af3b76`（预取）、`d036b45`（单遍 RFF）、`32d6612`（流式评估与数据加载）、`ddafe1b`（基准）、`970b1e6`（完整评估计时）、`6a15379`（sync H2D 计时与最终 77 项测试）。
