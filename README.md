# cluster_test3

设备无关的 PyTorch 集群计算、通信与训练基准测试套件。通过 `--device`、`--plugin` 和 `--backend` 接入目标加速卡及集合通信后端，支持离线运行与外部数据包加载测试。

---

## 一、环境准备

先安装目标加速卡配套驱动、PyTorch 及设备/通信插件（推荐 Python 3.12，最低 3.10），再安装数值依赖：

```bash
python3 -m pip install -r requirements.txt
# 纯 CPU 自检可用：python3 -m pip install -r requirements-cpu.txt

# 可选：运行基础单元测试确认环境可用
python3 -m unittest discover -s tests -v
```

---

## 二、准备外部数据包（推荐）

使用另行提供的下载链接拉取并校验数据包（压缩包约 `2.75 GiB`，解压后约 `11.5 GB`，支持断点续传）：

```bash
mkdir -p bench_data && cd bench_data

# 1. 下载（将 <DATASET_DOWNLOAD_URL> 替换为另行提供的链接）
curl -fL -C - -o bench_dataset_v1.tar.gz "<DATASET_DOWNLOAD_URL>"

# 2. 校验 SHA-256 并解压
echo "98b2ef52f5c4b2ac089f01d1d645462ab25ffe9a1649c010594d92f5cbc8f6e9  bench_dataset_v1.tar.gz" | sha256sum -c -
tar -xzf bench_dataset_v1.tar.gz
(cd bench_dataset_v1 && sha256sum -c SHA256SUMS.txt)
cd ..
```

> 如暂不接入外部数据包，去掉下文命令中的 `--dataset-dir` 与 `--dataset-steps` 即可使用随仓轻量数据运行其余全部测试。

---

## 三、运行步骤

先按目标平台设置设备与后端变量：

```bash
export DEV="<目标PyTorch设备类型>"        # 单机多卡时填写类型名，省略卡号
export PLUGIN="<后端插件模块名>"          # 无需显式导入时留空
export BACKEND="<集合通信后端名>"         # 如厂商注册的分布式通信后端
```

### 1. 功能与数值验收（`smoke.sh`）

整条命令返回码为 `0` 且末尾输出 `"pass": true` 即通过验收：

```bash
# 单卡
bash smoke.sh --device "$DEV" ${PLUGIN:+--plugin "$PLUGIN"} --precision bf16

# 单机 8 卡
NPROC=8 bash smoke.sh --device "$DEV" ${PLUGIN:+--plugin "$PLUGIN"} \
  ${BACKEND:+--backend "$BACKEND"} --precision bf16
```

### 2. 单机 8 卡标准全套基准（主入口）

一键依次运行全部测试阶段并自动打包结果：

```bash
bash run_all.sh \
  --mode standard \
  --device "$DEV" \
  ${PLUGIN:+--plugin "$PLUGIN"} \
  ${BACKEND:+--backend "$BACKEND"} \
  --precision bf16 \
  --nproc-per-node 8 \
  --micro-groups 1 \
  --accum 32 \
  --steps 30 \
  --dataset-steps 60 \
  --timing-warmup 20 \
  --dataset-dir "$PWD/bench_data/bench_dataset_v1" \
  --run-id baseline_node1
```

- 显存充裕时可将 `--micro-groups 1 --accum 32` 改为 `--micro-groups 2 --accum 16`（两种设置对应同一全局批量）。
- 如平台提供遥测或硬件体检命令行，可附加 `--smi-cmd "<命令>"` 与 `--health-cmd "<命令>"` 自动采样。
- 快速冒烟可将 `--mode standard` 改为 `--mode quick`；深度复测可用 `--mode full`。

### 3. 多机多卡测试（如双机 16 卡，可选）

在所有节点同时启动，仅修改各节点的 `--node-rank`（`0`、`1`、…），`--master-addr` 填写 0 号节点互通 IP：

```bash
bash run_all.sh \
  --mode standard \
  --stages comm train \
  --device "$DEV" \
  ${PLUGIN:+--plugin "$PLUGIN"} \
  ${BACKEND:+--backend "$BACKEND"} \
  --precision bf16 \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr "<NODE0_IP>" \
  --master-port 29500 \
  --nproc-per-node 8 \
  --micro-groups 1 \
  --accum 32 \
  --scaling both \
  --run-id baseline_2node
```

---

## 四、测试阶段与档位说明

| 阶段 | 独立脚本 | 主要采集指标 |
| :--- | :--- | :--- |
| `env` | `benchmarks/bench_env.py` | 软硬件版本、CPU/NUMA/内存、设备列表、磁盘与 `/dev/shm` 读写带宽及 4K 随机读 IOPS、可选健康探针 |
| `roofline` | `benchmarks/bench_roofline.py` | 单卡隔离与全卡并发 GEMM 算力、显存拷贝带宽、60 秒满载拷机稳定性与卡间离散度 |
| `comm` | `benchmarks/bench_comm.py` | `all_reduce` / `all_gather` / `reduce_scatter` / `all_to_all` / `broadcast` 各消息尺寸时延、AlgBW、BusBW 与正确性校验 |
| `verify` | `verify.py` | 固定输入前向、损失、梯度与采样数值精度校验 |
| `train` | `benchmarks/bench_train.py` | 单卡/多卡/多机训练稳态步时（均值/P50/P90/P95/漂移）、吞吐、有效算力、扩展效率、峰值显存、分阶段耗时剖析及外部数据加载验证损失 |
| `layers` | `benchmarks/bench_layers.py` | 单卡前反向各模块耗时拆解与占比 |

- `--mode quick`：短窗口快速冒烟（`env`、`roofline`、`comm`，传 `--dataset-dir` 时补跑 1 步数据加载检查）。
- `--mode standard`（推荐）：运行全部 6 个阶段与标准 60 秒拷机。
- `--mode full`：提高通信与模块剖析重复次数，并默认同时测试强/弱扩展。
- 所有独立脚本均支持 `--smoke` 参数快速调试。

---

## 五、优化要求与结果回传

本仓库提供未做硬件特化的基础实现。建议**先用原版代码跑出基线结果**，再针对目标设备自行做算子、内存、通信或数据加载优化并用相同参数复测。优化时请遵守以下要求：

1. **保持等价**：不得改动模型结构、参数规模、纯 BF16 精度与默认训练超参；优化后的代码必须通过 `verify.py --precision bf16`（输出 `"pass": true`），且不得静默回退。
2. **保持同口径**：单机 8 卡主对标保持同一全局批量（`--micro-groups 1 --accum 32` 或 `--micro-groups 2 --accum 16`）；多机强扩展保持全局批量不变，弱扩展保持单卡累积步数不变。
3. **保持公正计时**：稳态步时必须按全局设备同步窗口计算，不可跳过或将优化器、梯度裁剪、参数同步等步骤移出计时区间。
4. **回传内容**：每次运行会在 `runs/` 下生成自洽归档包 `runs/bundle_<run_id>.tar.gz`（含全部 JSON、日志与 `SHA256SUMS.txt`）。请直接回传该压缩包（多机测试回传各节点压缩包；如有优化版本，请一并回传基线包、优化包及改动说明）。

许可与第三方声明见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt)。
