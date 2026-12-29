# 数据与预处理

CDC FluSight 的 [每周新增流感住院人数](https://github.com/cdcepi/FluSight-forecast-hub/blob/main/target-data/target-hospital-admissions.csv) 可能随时间修订。Day 1 记录的源 CSV Git blob 为 `de91a23936fcd352dc18bd3bf40c529da79ba160`。这里使用十州的汇总计数，州代码按字符串读取，保留 06 的前导零。

1. [Day 1](notebooks/毕设Day1_执行与验收.ipynb) 按州、目标周构造连续八周输入和下一周标签。[原始整理表](notebooks/week1_results/20261222_215809_313490/十州流感住院周数据.csv) 和窗口表属于预处理记录。
2. [Day 2](notebooks/毕设Day2_执行与验收.ipynb) 计算两周平均对数增速、增速变化及一步外推水平。[一页推导](results/Day2/毕设Day2_机理特征一页推导.pdf) 和 [加州算例](figures/加州_两周增长率与一步外推.png) 可用于手算核对。
3. 早期预处理文件含独立测试期的日期和公开观测，单独保存在本目录。训练和论文复算只读取三个实验目录下的 dev.npz 或 [validation.npz](../repro/validation.npz)。请勿用包含留出期的 day1.npz 或 day2.npz 替换开发集输入。

| 目标周日期 | 样本数 | 用途 |
| --- | ---: | --- |
| 2022-04-02 至 2024-06-29 | 1,180 | 拟合及计算标准化参数 |
| 2024-07-06 至 2025-06-28 | 520 | 早停、选轮次和探索性比较 |
| 2025-07-05 至 2026-06-27 | 520 | 留出，当前未评分 |

开发集键 X、Y、S、T 分别表示八周窗口、下一周人数、州代码和目标日期，tr 与 va 是互斥布尔掩码。相邻窗口共享七周，不能当作独立重复试验。
