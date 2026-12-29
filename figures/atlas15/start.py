from pathlib import Path
import json,io,base64,numpy as np
root=Path('../..')
src=root/'paper/研究资料'
out=root/'figures/generated'
out.mkdir(exist_ok=True)
assets=Path('assets');assets.mkdir(exist_ok=True)
old=Path('../art.py').read_text('utf8')
def part(a,b):return old[old.index(a):old.index(b)]
exec(part('import pymupdf','out=Path')+part('doc=pdf.open()', 'def neural(').replace('/   29','/   18').replace('平方误差之和 + 权重平方和，截距不惩罚','平方误差之和 + 权重平方和，惩罚系数为 1，截距不惩罚'))
exec(part('def para(','def overview('))
nb=json.loads(next(src.glob('*.ipynb')).read_text('utf8'))
s=next(''.join(c['source']) for c in nb['cells'] if "encoded = '" in ''.join(c['source']))
with np.load(io.BytesIO(base64.b64decode(s.split("encoded = '")[1].split("'")[0])),allow_pickle=False) as z:
 X,Y,S,va,tr=[z[k] for k in ('X','Y','S','va','tr')]
 P={(str(k),int(j)):v for k,j,v in zip(z['names'],z['seeds'],z['pred'])}
assert len(P)==81
y=Y[va];u=np.log1p(X[va]);r=(u[:,-1]-u[:,-3])/2;dr=r-(u[:,-2]-u[:,-4])/2
phase=np.where(r>0,np.where(dr>=0,'A','B'),'C')
def err(m,n=3,log=False):
 a=np.stack([P[m,j] for j in ([0] if (m,0) in P else range(42,42+n))])
 return np.log1p(a)-np.log1p(y) if log else a-y
def dif(a,b,n=3,log=False):return abs(err(a,n,log))-abs(err(b,n,log))
data={}
for line_ in (root/'paper/JLU_Supplement_15.tex').read_text('utf8').splitlines():
 row=line_.rstrip('\\').split(' & ')
 if len(row)==7 and (row[0],0 if row[0] in ('M0','E','Ridge-8') else 42) in P and row[0] not in data:
  m=row[0];e=err(m);a=abs(e).mean(1)
  metrics=[a.mean(),a.std(ddof=1) if len(a)>1 else None,np.sqrt((e**2).mean(1)).mean()]+[abs(e[:,phase==p]).mean() for p in 'ABC']
  assert [f'{x:.2f}' if x is not None else '--' for x in metrics]==row[1:],m
  data[m]=row[1:]
assert len(data)==15
print('15 groups verified',list(data))
high=np.array([v>max(X[tr&(S==k),-1]) for v,k in zip(X[va,-1],S[va])])
assert sum(high)==80
for log in [False,True]:
 diff=dif('M1-D','M1',10,log)
 print('high contribution',diff[:,high].sum()/diff.sum())
for m in ['M1','M2','M2-Q','M3','M4','M4-Q']:
 print(m,dif(m+'-D',m).mean())
models={x.split('|')[0]:x.split('|') for x in Path('../models.txt').read_text('utf8').splitlines() if x.split('|')[0] in data}
models['M0'][-1]='预测只使用最后一周的观测，为其余方法提供最简单的参照。'
models['E'][-1]='相比 M0，MAE 降低 1.46 人，RMSE 却增加 96.15 人，说明大误差更突出。'
models['Ridge-8'][-1]='三个基准中 MAE 最低。六个增量网络均低于这一基准，六个水平网络均高于它。'
models['M1'][-1]='只用 GRU 编码八周历史。对比 M2 可看增长分支的作用，对比 M1-D 可看目标的作用。'
models['M2-Q'][-1]='相同四周历史下，二次趋势组比增长特征组 M2 的 MAE 高 14.87 人。'
models['M2-Q-D'][-1]='15 组中验证 MAE 最低。相比 M2-D，三种子少错 1.83 人，十种子少错约 0.64 人。'
models['M3'][-1]='原定主比较的参照组。与 M1 比较，整套系统的 MAE 降低 16.28 人。'
models['M4-Q'][-1]='比 M4 平均多错 12.31 人。种子间 MAE 标准差为 37.48 人，结果随训练波动较大。'
models['M4-Q-D'][-1]='相比 M4-Q，改为增量预测后少错 33.64 人。与同批 M4-D 相比则多错 3.47 人。'
models['M4-Q-D'][-2]='M4-Q、M4-D'
models['M2-Q-D'][-2]='M2-D、M2-Q'
models['M4-D'][-1]='相较 M3-D，加入 F 后三个种子的 MAE 均上升，平均多错 2.12 人。'
models['M4-D'][-2]='M3-D、M4'
models['M2-D'][-1]='相较 M1-D，加入 F 后少错 4.05 人，改善幅度小于水平预测时的 21.38 人。'
models['M2-D'][-2]='M1-D、M2'
def group(i):
 return ['预测基准','普通 GRU  ·  水平','普通 GRU  ·  增量','冻结 Qwen  ·  水平','冻结 Qwen  ·  增量'][(i-1)//3]
def title(m,b,f,t):
 if m in ['M0','E']:return b
 if m=='Ridge-8':return '八周岭回归预测对数增量'
 return ('GRU' if b=='GRU' else 'GRU + 冻结 Qwen')+'  ·  '+{'无':'无辅助分支','增长 F':'增长特征 F','二次 Q':'二次趋势 Q'}[f]+'  ·  '+('对数水平' if t=='水平' else '对数增量')
def neural(m,b,f,t):
 q=b!='GRU';d=t!='水平';z=f=='无'
 a={'增长 F':('最近四周的增长特征 F','增速、增速变化、一步外推对数水平'),'二次 Q':('最近四周的二次趋势 Q','最小二乘拟合 a + bτ + cτ²/2，取 (a, b, c)'),'无':None}[f]
 x1,x2=180,480
 h=48 if q else 60; y0=111 if q else 116
 step=69 if q else 89
 y1=y0+step+5;y2=y1+step;y3=y2+step+5
 box(330,y0,370,h,'该州过去 8 周的新增住院人数','逐周计算对数水平 u = ln(1 + Y)')
 if not z:arrow(406,y0+h,y1,x2)
 arrow(254 if not z else 330,y0+h,y1,x1)
 box(x1,y1,258,h,'八周对数序列','按训练期对数水平的均值和标准差缩放')
 box(x1,y2,258,h,'单层 GRU 编码器','取最后时刻的 64 维隐状态')
 arrow(x1,y1+h,y2)
 if not z:
  box(x2,y1,258,h,*a,1)
  box(x2,y2,258,h,'辅助网络 · 3 → 16 → 32','逐列标准化后编码，隐层使用 ReLU',1)
  arrow(x2,y1+h,y2)
 else:
  box(x2,y2,258,h,'补入 32 维零向量','不使用辅助特征，不训练辅助网络',4)
 for x,xn in [(x1,260),(x2,400)]:arrow(x,y2+h,y3,xn)
 box(330,y3,358,h,'按特征维拼接','64 维序列表示 + 32 维'+('零向量' if z else '辅助表示')+' → 96 维',2)
 if q:
  y4=y3+step+3
  arrow(399,y3+h,y4,x2)
  box(x1,y4,258,48,'固定任务提示','分词与词嵌入 → 17 个文本 token',1)
  box(x2,y4,258,48,'线性投影 · 96 → 2048','形成 1 个连续数值 token')
  for x,xn in [(x1,250),(x2,410)]:arrow(x,y4+48,476,xn)
  box(330,476,403,44,'按顺序拼接为 18 × 2048 的输入序列','17 个提示 token 在前，数值 token 在末位',2,14.7)
  arrow(330,520,539)
  box(330,539,403,46,'冻结 Qwen3-1.7B','读取末位隐状态，训练时底座权重保持不变')
  heady,headsize,rest,resth,final=603,36,658,42,719
 else:
  heady,headsize,rest,resth,final=508,58,603,54,695
 arrow(330,585 if q else y3+h,heady)
 box(330,heady,398,headsize,'层归一化 → 线性回归','' if q else '将 96 维拼接表示映射为一个标量',0)
 arrow(330,heady+headsize,rest)
 if d:
  path([(515,y0+h/2),(634,y0+h/2),(634,rest-11),(486,rest-11),(486,rest-3)],teal,1.4,True,True)
  txt(580,y0+h/2-13,'保留末周 u(t)',11.5,teal,1,'c')
 box(330,rest,398,resth,'还原对数增量，叠加末周水平' if d else '还原下一周对数水平','预测对数水平 = u(t) + 反标准化后的增量' if d else '用训练期对数水平的均值和标准差反标准化',2,14.7)
 arrow(330,rest+resth,final)
 box(330,final,398,45 if q else 57,'下一周新增住院人数','预测值 = max{0, exp(预测对数水平) − 1}',3)

