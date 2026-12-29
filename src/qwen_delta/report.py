from evaluate import *
run=read('finished.json')
lines=['# 冻结 Qwen3-1.7B 的流感住院人数对数增量预测','',
       '美国十州，过去 8 周预测下一周。训练 1,180 个州周，验证 520 个州周。三组各用种子 42、43、44，按验证 MAE 最小值选轮次，未使用独立测试集。','',
       '## 总体结果','','| 模型 | MAE ± 标准差（人） | RMSE（人） | 平均偏差（人） | 方向准确率 |','|---|---:|---:|---:|---:|']
for a in summary[:3]:
    lines.append('| {model} | {mae:.2f} ± {mae_sd:.2f} | {rmse:.2f} | {bias:+.2f} | {trend:.2%} |'.format(**a))
lines+=['', '## 同种子配对差值','', '以下为前者减后者的 MAE，负数表示前者误差更小。州数按各州三种子平均 MAE 比较。','',
        '| 比较 | 42 | 43 | 44 | 平均差（人） | 改善州数 |','|---|---:|---:|---:|---:|']
for a in pairs:
    if a['subset']!='all':continue
    wins=sum(b['delta_mae']<0 for b in pairs if b['model']==a['model'] and b['reference']==a['reference'] and b['subset'].startswith('state_'))
    lines.append('| {model} − {reference} | {diff_42:+.2f} | {diff_43:+.2f} | {diff_44:+.2f} | {delta_mae:+.2f} | '.format(**a)+str(wins)+'/10 |')
lines+=['','## 各阶段的 MAE（人）','','| 阶段 | 州周数 | M3-D | M4-D | M4-Q-D |','|---|---:|---:|---:|---:|']
for code,name in zip('ABC',['增长且增速未降','增长放缓','持平或下降']):
    lines.append(f'| {name} | {sum(phase==code)} | '+' | '.join(f"{a['mae']:.2f}" for a in summary if a['subset']==code)+' |')
lines+=['','## 最佳权重','', '| 文件 | 最佳轮次 | 训练轮次 | 验证 MAE | 验证 RMSE |','|---|---:|---:|---:|---:|']
for a in best:
    lines.append('| {model}_{seed}.pt | {best_epoch} | {epochs} | {mae:.2f} | {rmse:.2f} |'.format(**a))
gap=max(b['reload_max_gap'] for b in best)
lines+=['','## 结果解释','', 'M3-D 无辅助分支，M4-D 加入增长特征，M4-Q-D 使用四周二次拟合。后两种表示共享曲率，二者的差异不能单独证明曲率有效。平均偏差为预测减实际。三种子的标准差反映训练波动，无法代替跨流感季的不确定性估计。验证集同时用于早停，结果仅用于方案比较。','',
        f"九份最佳权重均已重新加载，验证预测最大绝对差为 {gap:.7g} 人。含预检和复核在内共耗时 {run['elapsed']/60:.2f} 分钟，PyTorch 峰值显存分配 {run['peak_cuda_bytes']/2**30:.2f} GiB。详细设置和复算步骤见 README.md。"]
(root/'实验结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
