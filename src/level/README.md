# 流感住院人数一步预测　第二周实验

**阅读顺序**　先看根目录下的 repro，再打开 results/paired.csv，逐个种子读取 M4 减 M3 的误差差。负数代表 M4 平均绝对误差更低。第三周的留出测试数据没有打包，也没有参与早停或评分。

## 实验分组

- M0 直接沿用最近一周的人数，E 是两周局部指数外推。两组均无需训练，表格中的种子 0 是占位符。
- M1 用 64 维 GRU 隐状态补 32 个零，接归一化和线性回归头。M2 把补零替换为三项机理特征经 3、16、32 维 MLP 编码的输出。
- M3、M4 采用相同的两种输入设计，分别投影成一个 2,048 维连续向量，拼在 17 个固定文本位置后。冻结 Qwen3-1.7B，最后一个位置经过 LayerNorm 和线性回归头输出一个标量。
- 三个种子为 42、43、44。每组独立优化，配对模型共享部分的初始化一致。同种子训练的洗牌次序一致。不同模型的损失求和，各自裁剪梯度并更新自己的优化器，参数之间没有共享更新。

## 数据与评价

dev.npz 包含 1,180 个训练窗口和 520 个验证窗口。数据来自 Day 1 的 CDC FluSight 固定快照，原始 CSV 的 Git blob 为 de91a23936fcd352dc18bd3bf40c529da79ba160。源表 https://github.com/cdcepi/FluSight-forecast-hub/blob/main/target-data/target-hospital-admissions.csv 之后可能修订。本实验模拟逐周回顾性预测，不代表实时版本表现。每州 118 个训练样本、52 个验证样本。相邻窗口共享七周，不能视为独立重复试验。

标准化只用训练数据。使用标准化对数标签的 Huber 损失，delta 为 1。AdamW 学习率 0.0003，权重衰减 0.01，梯度范数上限 1，批量 16，最多训练 30 轮，验证 MAE 连续 5 轮未降低则停止。只按未取整的原人数 MAE 选择检查点。预测逆变换后截断至非负值。方向命中率按预测四舍五入至整数后，与真实值相对上周的变化符号比较。训练重复的标准差使用样本标准差。平均 MAE 取三次单独评分的平均值。

## 文件说明

| 路径 | 内容 |
|---|---|
| results/summary.csv、metrics.csv | 模型汇总与分种子指标，误差单位为人，比例用 0 到 1 表示 |
| results/validation.csv | 模型、种子、州、目标日期、上一周、真实值、预测值及增长指标。读取 location 时保留字符串 |
| results/paired.csv | 同种子、同一州周配对。gain_pct 为相对参照减少的百分数，states_better 和 weeks_better 分别按州、按周汇总 |
| results/paired_by_state.csv、paired_by_week.csv | 逐州和逐周的配对 MAE 差 |
| results/state.csv、phase.csv | 各州及各阶段验证表现。low 单列且可重叠。bias 为预测减实际，over_amount 为误差正部的平均 |
| results/training.csv、best.csv | 学习曲线数据、最佳轮次及从保存权重重算的结果 |
| results/protocol_lock.json | 固定模型组、评价和分层规则、脚本与检查点摘要 |
| gru、qwen | 最佳可训练权重、预测数组、标准化参数、梯度检查、训练记录及各组联合耗时 |

## 复核已有结果

在解压目录打开 PowerShell。只读表格与核验模型摘要时，用安装了 NumPy、pandas 的 Python 运行下面的命令。不要从 Excel 重新保存 CSV，以免改变地区代码和浮点精度。

~~~powershell
python check.py
~~~

## 从头训练

为保留本次结果，将新实验输出到另一个文件夹。复现环境为 Python 3.12、CPU 版 PyTorch 2.8.0。冻结骨干使用 BF16，可训练部分为 FP32。重新训练需要足够的内存和 BF16 支持。建议先运行前两条训练相关命令检查环境，已有相同的 Hugging Face 本地权重时可略过 get_weights.py 并直接指定目录。该下载脚本约需 4.1 GB 模型文件，校验 SHA-256。GGUF 格式不适用于此接口。

~~~powershell
python -m pip install -r requirements.txt
python run.py --threads 1 --out rerun/gru
python get_weights.py Qwen3-1.7B
python run.py --threads 8 --backbone Qwen3-1.7B --out rerun/qwen
python evaluate.py --folder rerun
~~~

脚本在每轮结束后保存 resume.pt。中断时将相同命令指向同一个 rerun 子目录会从最后完整轮继续。交付包保留各组验证最优的可训练权重，不包含临时优化器文件和公开模型大文件。重训结果可能受硬件浮点运算和依赖版本影响。若更换 GPU，先检查 BF16 支持和 16 样本核对结果。原实验在 CPU 上运行，未测量 GPU 显存。

## 实现核验

训练使用固定文本嵌入。每次前向重新计算全部 28 层。线性映射对相同提示词只计算一次，注意力计算时显式还原各样本自己的 18 个位置，位置 0 至 16 属于提示词，位置 17 为本样本的连续向量。因果掩码让提示词不读取后接数值。数值位置之间完全隔离。mask_check.json 记录与独立序列输入计算的差值，以及前两条输出对其他样本数值向量的梯度。overfit16.json 记录热身损失及各层梯度，完成后重新初始化网络进行正式训练。计时为整批实验共同运行时间，不能用它声称某一个模型的推理速度。

模型来源 https://huggingface.co/Qwen/Qwen3-1.7B 。qwen/revision.json 和 sha256.txt 标识核验的实际版本。若在 Windows 解压后运行 check.py，需保留程序源文件的原始换行及编码。
