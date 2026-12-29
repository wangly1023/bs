# 训练、重载与复核

以下命令均从仓库根目录执行。建议为 CPU 和 CUDA 实验分别建环境。若只核对论文表格，使用 [根目录说明](../README.md) 的 NumPy 流程即可。原训练记录中可能出现探索阶段的模型名称，正式范围以正文和 [权重索引](../repro/coverage.csv) 为准。

| 目录 | 对应实验 | 主要文件 |
| --- | --- | --- |
| [level](level/) | M1、M2、M3、M4，另含 M0 与 E | run.py、gru/、qwen/、results/ |
| [trend](trend/) | M2-Q、M4-Q、普通 GRU 的 D 与 R、Ridge-8 | train_level_gru.py、train_q.py、train_delta.py、evaluate.py |
| [qwen_delta](qwen_delta/) | M3-D、M4-D、M4-Q-D | run.py、verify.py、results/ |

## CPU 实验

原记录使用 Python 3.12、PyTorch 2.8.0。按平台安装对应的 PyTorch，然后按实验目录安装依赖。使用单独的输出目录保留原始权重。

```bash
python -m pip install -r src/level/requirements.txt
python -B src/level/check.py
python src/level/run.py --threads 1 --out rerun/gru
python src/trend/train_level_gru.py --out rerun/level_gru
python src/trend/train_delta.py --out rerun/delta
python src/trend/predict.py --verify
```

level/check.py 检查当前归档脚本和权重哈希并复算本批指标。level/run.py 是初始水平训练入口，按论文范围保留 M1–M4。train_level_gru.py 使用相同的 GRU、训练集缩放、AdamW、Huber 损失及 MAE 早停逻辑，覆盖无分支、F 和 Q 各十个种子。它训练结束后才与原预测比较。重新训练的 24 个缺失组合使用 Python 3.13、PyTorch 2.15.0+cpu，详见 [差异表](../repro/coverage.csv)。

predict.py 的默认严格检查针对原训练环境，不同 PyTorch、CPU 指令和矩阵形状可能引入数值差。跨版本检查可加 `--report rerun_gaps.json`，它会输出逐次误差，不以原环境的浮点阈值判定通过。原验证日志保留在各实验目录。权重只应从可信来源载入。

## 冻结 Qwen3-1.7B

首次下载需要网络与约 4.1 GB 空间。get_weights.py 使用 [固定版本](level/qwen/revision.json) 和 [文件哈希](level/qwen/sha256.txt)。已有相同模型可直接传本地目录。水平路径使用 CPU、BF16 骨干及 FP32 可训练层。

```bash
python src/level/get_weights.py Qwen3-1.7B
python src/level/run.py --backbone Qwen3-1.7B --threads 8 --out rerun/qwen
python src/level/evaluate.py --folder rerun
python src/trend/train_q.py --backbone Qwen3-1.7B --out rerun/M4Q
python src/trend/predict.py --backbone Qwen3-1.7B --verify
```

增量路径原环境使用 PyTorch 2.7.1+cu126、Transformers 4.51.3 和 CUDA。换用对应环境后执行下列命令。verify.py 从根目录 Qwen3-1.7B 或 QWEN_DIR 指定目录读取第一分片，仅使用骨干。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r src/qwen_delta/requirements.txt
python src/qwen_delta/verify.py
python src/qwen_delta/run.py --backbone Qwen3-1.7B --device cuda --out rerun/qwen_delta
```

## 表格归属

- [论文复算](../repro/verify.py) 使用所有 15 组的历史预测，不因本机重训变化。R 组单列在 [S3](../repro/S3.csv)。
- trend/evaluate.py 读取该批 D、R、M4-Q 的保存预测，配合归档水平模型，重建本批中间表。依次运行 evaluate.py、robustness.py 和 breakdown.py 可以重算配对、区块重采样、删周及分层结果。两张较大的逐行 CSV 按需生成。qwen_delta/evaluate.py 单独计算最后三组增量结果。
- 新训练的输出位于 rerun，默认复核使用归档路径。原始论文表格的更新需要另行固定完整的新预测集。不同批次的软硬件环境存在差异，跨批比较应谨慎。
