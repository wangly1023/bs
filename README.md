<div align="center">

# 基于早期指数增长特征与大语言模型的流感住院人数短期预测研究

吉林大学 · 数学与应用数学 · 本科毕业论文初稿

[论文 PDF](paper/原稿对照/JLU_Thesis_15.pdf) · [补充材料](paper/原稿对照/JLU_Supplement_15.pdf) · [模型图册](figures/流感住院预测_15组模型图册与研究总结.pdf) · [验证结果](repro/tables/01_models.csv) · [权重索引](repro/coverage.csv)

</div>

使用美国十个州过去八周的新增流感住院人数，预测下一周人数。研究考察两个问题：显式加入局部增长特征能否改善预测？预测对数增量、再加回末周对数水平，能否减轻高峰期低估？两条网络路径分别采用普通 GRU 和接入冻结 Qwen3-1.7B 的 GRU。Qwen 接收固定提示和连续向量，输出经回归头转为数值，不生成文本，也不使用外部疫情报道。

**研究状态**　当前报告历史验证集上的探索性结果。训练集 1,180 个州周，验证集 520 个州周。验证集用于选择最佳轮次，独立测试表 S7 留空。

## 快速复算

只需要 Python 3.10+ 和 NumPy，无需下载 Qwen 或使用 GPU。前两行用于首次克隆，已进入仓库根目录时从第三行开始。

```bash
git clone https://github.com/wangly1023/bs.git
cd bs
python -m pip install -r requirements.txt
python repro/verify.py
python repro/audit.py
```

- 第一个脚本检查数据哈希、时间切分、窗口衔接与三个基准，再用 [归档预测](repro/validation.npz) 重建 [十张表](repro/tables)。共 81 个模型与种子组合，42,120 条验证预测。
- 第二个脚本核对三套训练数据、逐次保存的预测与权重文件，生成 [来源和差异](repro/coverage.csv) 及 [S3 标签尺度对照](repro/S3.csv)。脚本不加载神经网络。重载与重训方法见 [实验说明](src/README.md)。

## 15 组实验

三个基准分别为末周延续 M0、指数外推 E 和对数增量岭回归 Ridge-8。其验证 MAE 依次为 139.00、137.54 和 109.69 人。下表为各组在种子 42、43、44 上分别评分后得到的平均 MAE，单位为人。

| 网络与预测目标 | 无辅助分支 | 增长特征 F | 二次趋势 Q |
| --- | ---: | ---: | ---: |
| GRU · 水平 | M1 · 140.21 | M2 · 118.84 | M2-Q · 133.70 |
| GRU · 增量 | M1-D · 101.63 | M2-D · 97.58 | **M2-Q-D · 95.75** |
| 冻结 Qwen · 水平 | M3 · 123.93 | M4 · 125.31 | M4-Q · 137.62 |
| 冻结 Qwen · 增量 | M3-D · 98.39 | M4-D · 100.51 | M4-Q-D · 103.98 |

在六组相同输入与网络的对照中，改用增量目标后验证 MAE 均下降。增长特征在普通 GRU 水平模型上的改善较大，冻结 Qwen 水平模型的 MAE 则上升 1.38 人。GRU 增量组中，Q 相对 F 的优势在 [十种子扩展](repro/tables/02_ten.csv) 中缩小到约 0.64 人。模型排序只适用于当前验证集。三组 R 单独用于补充材料的标签尺度分析。

![十五组模型的输入、输出、对照和验证指标](figures/流感住院预测_15组模型对比表.png)

## 数据与文件

| 目录 | 阅读入口 |
| --- | --- |
| [data](data/) | [数据来源与时间边界](data/README.md)、Day 1 滑动窗口和 Day 2 特征构建笔记 |
| [src](src/) | 水平、增量、二次趋势、冻结骨干训练与评价，分实验保存依赖和日志 |
| [repro](repro/) | [分种子指标](repro/tables/03_seeds.csv)、[配对比较](repro/tables/06_pairs.csv)、[误差尺度](repro/tables/10_scales.csv) |
| [figures](figures/) | [流程图源文件](figures/SVG/)、[模型对照表](figures/16_模型对比表.csv)、[两页研究总结](figures/流感住院预测_毕设研究内容总结.pdf) |
| [paper](paper/) | [研究方案](paper/研究资料/本科毕设研究方案_增长特征与对数增量_15组实验.ipynb)、[正文源文件](paper/JLU_Thesis_15.tex)、[补充材料源文件](paper/JLU_Supplement_15.tex)、[四周复核记录](paper/四周逐日复核与改稿记录.ipynb) |

**归档说明**　78 次网络实验中有 54 份原始最佳权重。M2-Q 的 42–51 和 M1、M2 的 45–51 共 24 份原始权重未找回，另存了按原配置训练的 [复现权重](src/trend/reconstructed/)。复现预测相对归档的最大逐条差异低于 0.008 人。论文表格始终使用原预测。另有 30 份 R 组原始权重。公开底座通过固定版本下载，仓库仅保存可训练参数及其配置。

## 论文与图表

[改稿指南](paper/00_从这里开始.md) 说明了如何按日定位 TeX 注释。原始稿件和对应 PDF 存放于 [原稿对照](paper/原稿对照/)。在 paper 目录下用 XeLaTeX 分别编译正文和补充材料两遍。重绘流程图需安装 PyMuPDF、NumPy 及 Windows 微软雅黑字体，在 figures/atlas15 中依次执行 `python finish.py` 和 `python verify.py`。

实验数据来自 [CDC FluSight](https://github.com/cdcepi/FluSight-forecast-hub)，骨干使用 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)。连续数值表示与冻结语言模型的组合参考 [PandemicLLM](https://github.com/wangly1023/PandemicLLM)。本文的任务、目标变量和实验设计详见正文。
