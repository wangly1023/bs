# 流感周新增住院人数预测｜M4-Q 与 GRU 对数增量实验

本目录只含训练期和验证期资料。早期水平模型直接读取 ../../repro/validation.npz。这次新训练 M4-Q 三个种子，以及六个 GRU 组各十个种子。最佳权重为每次训练验证人数 MAE 最低的轮次。训练和评分均不需要任何独立测试数据。

## 先看结果

- results/summary_primary.csv：各模型在共同种子 42、43、44 上的均值与 MAE 样本标准差。M0、E、Ridge-8 为确定性基准，seed=0，不重复三遍。
- results/summary_extended.csv：十种子 GRU（含补充材料 R 组），42–51。三种子是十种子的子集。每种子先在原人数上独立计分，再取均值。RMSE 同理。不平均预测，不按州人口加权。bias 等于预测减实际的平均，over 与 under 是正误差和负误差绝对值分别除以该组全部样本数。over_rate 是高估占比，trend 对非负预测四舍五入后检查相对末周的升、平、降方向。
- results/best.csv、training.csv：新模型逐次最佳轮次及逐轮记录。results/new_validation.csv 为新训练预测，all_validation.csv 为全部对齐预测。按 model、seed、location、target_date 唯一定位。
- results/paired.csv、paired_seed.csv、paired_state.csv、paired_week.csv：前者减后者的配对绝对误差差，负数表示前者更优。wins 按种子，states 和 weeks 先跨种子求均值后按州或周计数。交互差见 interaction_seed.csv 与 interaction_stage.csv。
- week_block_diagnostic.csv：固定各已选权重，先对州及共同种子平均，按目标周做 10,000 次循环区块重采样，块长 2、4、8，报告 2.5% 和 97.5% 分位点。仅用于观察季内结论的敏感性。drop4.csv：依次暂删 49 个连续四周窗口，均未重训。Feb 是 2025-02-01、08、15、22 四个目标周，其余周记 other。主结果保留全部 52 周。
- breakdown.csv：state_band 用各州训练期输入末周最高值分组，global_band 用所有训练目标的最大值分组。above 为严格大于，within 为其余。outcome 仅对 B 阶段按下周实际是否继续增长事后分组，不参与建模或预测。validation_keys.csv 和 train_ceiling.csv 可检查阈值。
- archive/frozen_history.json 保留原训练轨迹。历史批次中不在当前方案内的模型不参与统计。

## 模型定义

给定连续 8 周人数，u=log(1+人数)，预测下一周。M0 延续末周，E 按两周平均对数增速一步外推。Ridge-8 预测对数增量，输入八周未标准化的 u，最小化残差平方和加斜率系数平方和，截距不惩罚。

M1 为 GRU(1,64) 拼接 32 个零。M2 用 MLP(3,16,32) 编码 F，替代 32 个零。F 为 r=(u[t]-u[t-2])/2、dr=r[t]-r[t-1]、max(0,u[t]+r)。M2-Q 换用 Q，即以最近四周拟合 a+bτ+cτ²/2 得到的 (a,b,c)，τ=−3,−2,−1,0。c 与 dr 数学上相等。

M3、M4、M4-Q 分别用零、F、Q，接 96→2048 投影和冻结的 Qwen3-1.7B，17 个固定提示词 token 后接一个数值 token。M4-Q 的 Q 只表示二次拟合，不表示量化。所有这些组都回归下一周标准化对数水平。

-D 表示改为预测标准化对数增量 (d−训练均值)/训练增量标准差，d=u[t+1]−u[t]。-R 是额外尺度对照，回归 d/训练水平标准差。两者解码时先还原 d，再计算 max(0, expm1(u[t]+d))。-R 的标准化残差和直接预测水平使用同一单位。所有标准化参数都只在训练期计算。A 为 r>0 且 dr≥0，B 为 r>0 且 dr<0，C 为 r≤0。

## 本地复核

在本目录打开终端。原环境 Python 3.12、PyTorch 2.8.0+cpu，Qwen 使用 BF16。建议单独创建环境。只复算表格需要 NumPy 与 pandas。复核 GRU 另需 PyTorch。重训或验证 Qwen 才需要完整依赖与原始底座。不同硬件可能存在数值差异。

```bash
python -m pip install numpy==2.3.5 pandas==2.2.3
python evaluate.py
python robustness.py
python breakdown.py
```

复算会更新 results 下的同名表格，不会训练。需要重新载入模型时，先按平台安装 PyTorch 并安装 requirements.txt。

```bash
python -m pip install -r requirements.txt
python predict.py --verify
python predict.py --model M2-D --seed 42 --counts 50 52 55 68 80 100 125 148
```

上例是虚构的八周整数输入。若已有与 qwen/sha256.txt 一致的 Qwen3-1.7B 目录，直接用本地路径替换下面的 Qwen3-1.7B，跳过第一条。首条指令需要联网，按 qwen/revision.json 固定版本下载。归档未重复打包公开底座，M4Q/ 内的 .pt 存储完整可训练部分。predict.py 会检查底座文件校验和。

```bash
python get_weights.py Qwen3-1.7B
python predict.py --backbone Qwen3-1.7B --verify
python predict.py --backbone Qwen3-1.7B --model M4-Q --seed 42 --counts 50 52 55 68 80 100 125 148
```

## 从零训练

训练时使用独立的输出目录。M4Q 若存在 resume.pt 则会自动续训。每轮结束检查早停。训练脚本不会读取旧预测。每次训练最多 30 轮，耐心 5，批量 16，AdamW 学习率 0.0003，权重衰减 0.01，Huber 阈值 1，梯度范数上限 1。M4Q/mask_check.json 为批处理与分开推理的输出和梯度校验，overfit16.json 为 16 样本小批检查。默认复算路径仍指向归档数据。

```bash
python train_delta.py --out rerun/delta
python train_q.py --backbone Qwen3-1.7B --out rerun/M4Q
```

数据 dev.npz 含 X（按时间从早到晚的八周人数）、Y（下一周人数）、S（州编号）、T（目标日）、tr 与 va（互斥掩码）。训练 1180 行，目标日截至 2024-06-29，验证 520 行，2024-07-06 至 2025-06-28。归档预测依据州、日期、真实值逐条核对。模型按同一验证集选轮次，所有结论均为开发期探索结果。

附加诊断见 results/frozen_epochs.csv、results/frozen_selection.csv 与 results/omit_seed.csv。前两项将已有冻结组训练轨迹与本轮 M4-Q 并列。后一项每次排除一个共同种子，重新计算余下种子的平均误差差值，仅用于观察个别初始化对结论的影响。复算由 breakdown.py 完成。
