# Joker-v2 技术报告（LaTeX）

本目录是 Joker-v2 的中文技术报告源码，覆盖模型与 DW-ADMM 算法背景、GPU Infra 设计原理、Triton 算子与各模块代码实现。编译好的成品 PDF 为 `joker-v2-technical-report.pdf`。

## 编译

依赖：XeLaTeX 中文环境（`ctex` + `Noto Serif CJK SC` / `Noto Sans CJK SC` / `Noto Sans Mono CJK SC` 字体），或 Tectonic。

```bash
bash build.sh
```

编译脚本逻辑：
- 若系统同时存在 `latexmk` 与 `xelatex`，使用 `latexmk -xelatex`；
- 否则使用 Tectonic（默认从 `PATH` 查找，可用环境变量 `TECTONIC_BIN` 指定可执行文件路径）；
- 中间文件输出到临时目录（默认 `${TMPDIR:-/tmp}/joker-v2-report-build`，可用 `JOKER_REPORT_BUILD_DIR` 修改），不在源码目录残留 `.aux` 等文件；
- Tectonic 缓存目录默认为 `${XDG_CACHE_HOME:-$HOME/.cache}/tectonic`（可用 `TECTONIC_CACHE_DIR` 修改）；首次编译需联网拉取宏包，缓存就绪后可执行 `TECTONIC_OFFLINE=1 bash build.sh` 离线编译。

每次编译会把成品复制为 `joker-v2-technical-report.pdf`（中间文件只留在临时构建目录，不在源码目录生成 `main.pdf`）。修改正文后如需更新仓库中的 PDF，重新运行 `bash build.sh` 即可。

## 目录结构

- `main.tex`：封面、前言、阅读指南与章节装配。
- `preamble.tex`：版式、字体、宏包、代码样式、提示框与 TikZ 库。
- `chapters/`：第 1–12 章正文（模型与符号约定、原始算法、Infra 总体设计、各模块实现与基准测试）。
- `appendix/`：附录 A（GPU 基础概念与加速原理）、附录 B（代码公式速查）、附录 C（工程速查与参考文献）。
