from pathlib import Path
exec(compile(Path('start.py').read_text('utf8'),'start.py','exec'))
toc=[];links=[];files=[];clips=[]
def export(name,clip,parts):
 x,y,xe,ye=clip;w=xe-x;h=ye-y
 (assets/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}" width="{2*w}" height="{2*h}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white"/>'+'\n'.join(parts)+'</svg>',encoding='utf8')
 files.append(name);clips.append(clip)
def draw():
 for i,m in enumerate(data,1):
  m,b,f,t,pair,comment=models[m]
  start()
  if i%3==1:toc.append([1,group(i),i])
  toc.append([2,m+'   '+title(m,b,f,t),i])
  head(f'流感住院人数短期预测    /    图 {i:02}    ·    {group(i)}','模型对比表   16    /    研究总结   17–18')
  txt(31,78,m,23,navy,1)
  sx=31+fonts[1].text_length(m,fontsize=23)+18
  txt(sx,79,title(m,b,f,t),17,blue,1,'l',624-sx)
  k=len(svg)
  if i<=3:baseline(m)
  else:neural(m,b,f,t)
  export(f'{i:02}_'+m, (111,125,549,717) if i<=3 else (21,98,650,775 if i>=10 else 765),svg[k:])
  path([(31,780),(629,780)],line)
  mae,sd,rmse,*_=data[m]
  txt(31,802,'对照组    '+pair,12.8,navy,1)
  txt(629,802,'验证 MAE   '+mae+' 人      RMSE   '+rmse+' 人',12.4,teal,1,'r')
  txt(31,831,comment,13,ink,0,'l',598)
  footer('美国 10 州  ·  验证集 520 个州周  ·  '+('确定性基准评分一次' if sd=='--' else '随机种子 42、43、44 的指标均值'),i)
  links.extend([(i-1,(416,8,542,46),15),(i-1,(544,8,639,46),16)])
def comparison():
 start();head('流感住院人数短期预测    /    模型对比','验证期    2024.07.06 — 2025.06.28')
 txt(31,82,'15 组实验的结构与验证误差',23,navy,1)
 txt(31,116,'3 个预测基准与 12 组神经网络。每三行一组，图号与论文补充材料 S1 的模型顺序一致。',12.7,muted)
 rect(30,147,600,33,navy)
 xs=[40,76,157,250,335,443,494,555,621]
 for j,v in enumerate(['图','模型','预测结构','输入 / 辅助','目标','MAE','SD','RMSE','对照组']):
  txt(xs[j],163,v,11.4,'#FFFFFF',1,'l' if j<5 else 'r')
 for i,m in enumerate(data,1):
  m,b,f,t,pair,note=models[m];v=data[m]
  y=180+(i-1)*30
  if (i-1)//3%2==1:rect(30,y,600,30,'#F1F7FC')
  if i==9:rect(30,y,600,30,'#DDF3EF')
  if i in (4,7,10,13):path([(30,y),(630,y)],'#A8C3D7',.85)
  rect(30,y,3,30,[muted,blue,teal,violet,'#A9625D'][(i-1)//3])
  a=[f'{i:02}',m,{'八周岭回归':'岭回归','末周延续':'延续规则','一步指数外推':'指数外推'}.get(b,b),f,t,v[0],v[1].replace('--','—'),v[2],pair.split('、')[0]]
  for j,s in enumerate(a):
   txt(xs[j],y+15,s,11.7,teal if i==9 and j in [1,5,7] else blue if j==1 else muted if j in (0,6,8) else ink,int(j==1 or (j==5 and i==9)),'l' if j<5 else 'r',[31,78,87,79,53,50,48,57,62][j])
  links.append((15,(30,y,630,y+30),i-1))
 path([(30,631),(630,631)],line)
 txt(31,656,'M2-Q-D 的验证 MAE 最低，为 95.75 人。它使用普通 GRU、四周二次趋势和增量目标。',12.6,teal,1,'l',598)
 txt(31,698,'如何读表',14,navy,1)
 txt(31,726,'F 为增长特征，Q 为二次趋势，D 表示预测对数增量。冻结 Qwen 组先用 GRU 编码八周历史。',12,ink,0,'l',598)
 txt(31,750,'MAE 为平均绝对误差，RMSE 为均方根误差，SD 为 MAE 的种子间样本标准差，单位均为人。',12,ink,0,'l',598)
 txt(31,774,'三个基准各评分一次。神经网络取种子 42、43、44 的指标均值。对照组列给出一个优先比较对象。',12,ink,0,'l',598)
 txt(31,814,'在图册 PDF 中点击表格的任意一行，可跳到对应流程图。以上均为验证结果，独立测试尚未启用。',11.6,muted,0,'l',598)
 footer('研究方案第 4–5 章    /    论文表 4-2、表 5-1    /    补充材料 S1',16)
 export('16_模型对比表',(0,0,660,900),svg)
 toc.append([1,'15 组模型对比表',16])
def overview():
 start();head('流感住院人数短期预测    /    毕设研究总结','研究问题与方法    01 / 02')
 txt(31,83,'同样八周的历史，怎样利用增长信息？',22,navy,1)
 para(122,'两个州本周都新增住院 1,000 人，两周前分别为 500 人和 900 人。如果只沿用末周人数，两州的预测完全相同。如果延续近期增速，第一个州的预测更高。论文比较两种利用增长信息的方式。',12.8,22)
 rect(31,190,598,81,'#EAF4FB',None,10)
 txt(48,212,'输入端',13,blue,1);txt(114,212,'提取增速、增速变化和外推水平，帮助模型区分最近几周的变化。',12.6)
 txt(48,246,'输出端',13,teal,1);txt(114,246,'让模型预测下周对数增量，再加回本周已知的对数水平。',12.6)
 sec(307,'01','用过去八周预测下一周的新增住院人数')
 para(338,'采用 CDC FluSight 美国十州数据快照。按州连续取九周，前八周为输入，第九周为目标。按目标周划分训练集和验证集，分别有 1,180 和 520 个州周。逐周更新实测输入，验证期间固定模型权重。',12.8,22)
 sec(422,'02','从 SIR 早期指数近似构造局部增长特征')
 para(455,'流行初期若易感人数变化缓慢，感染人数可近似呈指数变化。记 u(t) = ln(1 + Y(t))。在流感季的每个预测时点，用最近四周计算增长向量 F 的三个分量。',12.8,22)
 for x,w,hdr,form in [(31,197,'两周平均对数增速','r(t) = [u(t) − u(t−2)] / 2'),(238,186,'增速变化','Δr(t) = r(t) − r(t−1)'),(434,195,'一步外推对数水平','max{0, u(t) + r(t)}')]:
  rect(x,506,w,61,pal[1][0],pal[1][1],10,.7);txt(x+w/2,524,hdr,12.3,pal[1][2],1,'c');txt(x+w/2,549,form,12,ink,0,'c',w-10)
 para(593,'在常参数、固定住院比例、忽略延迟且相关区间有效再生数不低于 1/2 等条件下，论文由发生率的对数凹性推导周住院均值的一步外推上界。该界不能直接套用于实际观测人数。',12.65,21)
 sec(667,'03','用交叉实验分开比较输入、目标与网络结构')
 para(699,'三个基准给出延续水平、延续增速和线性回归的参照。十二组神经网络交叉改变两种结构、三种输入与两种目标。Qwen 接收固定任务提示和一个连续数值 token，输出经回归头还原为人数。未使用随州或时间变化的外部文本。',12.6,21)
 para(779,'二次趋势 Q 与 F 均来自末四周，维度相同，辅助网络结构相同。二次拟合的曲率系数恰好等于增速变化，所以比较 F 与 Q 能评价整组表示的差异，无法单独识别曲率的贡献。',12.6,21)
 footer('基于早期指数增长特征与大语言模型的流感住院人数短期预测研究    /    第 1–4 章',17)
 toc.append([1,'毕设研究总结',17]);toc.append([2,'研究问题与方法',17])
def results():
 start();head('流感住院人数短期预测    /    毕设研究总结','主要发现与局限    02 / 02')
 txt(31,82,'改用对数增量后，六对网络的验证 MAE 均下降',21.5,navy,1)
 txt(31,119,'每行固定网络和输入，连线两端分别是增量组与水平组的平均绝对误差。单位为人，越低越好。',12.3,muted,0,'l',595)
 for x,c,label in [(221,teal,'对数增量'),(342,blue,'对数水平')]:
  rect(x,145,10,10,c,None,4);txt(x+17,150,label,11.5,c,1)
 txt(629,150,'MAE 降幅',11.5,muted,1,'r')
 for i,(m,name) in enumerate(zip(['M1','M2','M2-Q','M3','M4','M4-Q'],['GRU · 无分支','GRU · 增长 F','GRU · 二次 Q','冻结 Qwen · 无分支','冻结 Qwen · 增长 F','冻结 Qwen · 二次 Q'])):
  y=181+29*i+(7 if i>=3 else 0)
  if i==3:path([(31,y-18),(629,y-18)],line,1)
  txt(31,y,name,12,ink,1)
  a,b=[float(data[k][0]) for k in [m+'-D',m]]
  x1,x2=[203+(v-95)*6.75 for v in (a,b)]
  path([(x1,y),(x2,y)],'#B8CCD7',3)
  for x,c,v,dx,al in [(x1,teal,a,-10,'r'),(x2,blue,b,10,'l')]:
   rect(x-5,y-5,10,10,c,None,4.9);txt(x+dx,y,f'{v:.2f}',11.8,c,1,al)
  txt(626,y,f'{-dif(m+"-D",m).mean():.2f}',12,teal,1,'r')
 txt(31,362,'降幅由未舍入的逐条结果计算。冻结 Qwen 的水平组与增量组在不同设备上训练。',11.3,muted)
 sec(398,'01','增长特征的收益能否叠加？')
 para(429,'普通 GRU 加入 F 后，水平组少错 21.38 人，增量组少错 4.05 人。冻结 Qwen 的原定主比较中，M4 比 M3 平均多错 1.38 人，三个种子的方向不一致。增量组 M4-D 相比 M3-D 平均多错 2.12 人，三个种子均未改善。',12.6,21)
 sec(510,'02','哪些州周贡献了主要改善？')
 para(541,'80 个州周的末周人数超过本州训练窗口的末周最大值。十种子复核显示，M1-D 相对 M1 的人数 MAE 净降幅有 92.1% 来自这些窗口。改看对数绝对误差后占 64.1%。其余 440 个州周平均也少错 4.77 人。',12.6,21)
 para(615,'固定层归一化回归头的标准化输出有界。预测增量时，加回末周水平使预测范围随当前观测平移，为高位低估的缓解提供一种可能解释，尚不能证明模型已经触及理论上界。',12.6,21)
 sec(693,'03','能否据此确定最佳方法？')
 para(725,'M2-Q-D 的验证 MAE 最低。相比 M2-D，三种子少错 1.83 人，十种子少错约 0.64 人。两条路径的优劣也随输入和目标变化。接入 Qwen 会同时改变投影与读出，无法单独识别语言预训练的贡献。',12.6,21)
 txt(31,820,'本研究采用单季回顾性验证，验证集同时用于早停。超阈值分组属于事后探索，独立测试仍封存。',11.6,teal,1,'l',598)
 footer('验证依据    论文第 5–6 章、补充材料 S1–S2 及 S4–S6    /    十种子包含主表的三个种子',18)
 toc.append([2,'主要发现与局限',18])
draw();comparison();overview();results()
for srcno,area,dest in links:doc[srcno].insert_link({'kind':pdf.LINK_GOTO,'from':pdf.Rect(area),'page':dest,'to':pdf.Point(0,0)})
doc.set_toc(toc)
doc.set_metadata({'title':'流感住院预测｜15组模型流程图、对比表与毕设研究总结'})
doc.subset_fonts()
target=out/'流感住院预测_15组模型图册与研究总结.pdf'
doc.save(target,garbage=4,deflate=True);doc.close()
csvpath=assets/'16_模型对比表.csv'
with csvpath.open('w',encoding='utf-8-sig',newline='') as ff:
 w=csv.writer(ff);w.writerow(['图号','实验组别','模型','结构（冻结Qwen组先用GRU编码）','输入或辅助特征','目标或规则','验证MAE（人）','MAE种子间SD（人）','RMSE（人）','A 增长未放缓 MAE','B 增长放缓 MAE','C 非增长 MAE','建议对照','说明'])
 for i,m in enumerate(data,1):
  m,b,f,t,pair,note=models[m]
  w.writerow([i,group(i),m,b,f,t,*data[m],pair,note])
doc=pdf.open(target)
assert len(doc)==18 and len(doc[15].get_links())==15
for i,p in enumerate(doc):
 if i<15:assert list(data)[i] in p.get_text()
 if i<16:p.get_pixmap(matrix=pdf.Matrix(3,3),clip=pdf.Rect(clips[i])).save(assets/(files[i]+'.png'))
 if i in [3,8,10,13,14,15,16,17]:p.get_pixmap().save(f'p{i+1}.png')
import shutil
shutil.copyfile(assets/(files[-1]+'.png'),out/'流感住院预测_15组模型对比表.png')
summ=pdf.open()
summ.insert_pdf(doc,from_page=16,to_page=17,links=False)
for i,pg in enumerate(summ):
 pg.draw_rect((536,861,652,895),fill=(1,1,1),color=None)
 pg.insert_text((587,880),f'0{i+1}  /  02',fontsize=11,fontname='hebo',color=col(blue))
summ.save(out/'流感住院预测_毕设研究内容总结.pdf',deflate=True,garbage=4)
with zipfile.ZipFile(out/'流感住院预测_15张流程图与对比表.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in files:
  for ext in ['svg','png']:z.write(assets/(name+'.'+ext),ext.upper()+'/'+name+'.'+ext)
 z.write(csvpath,csvpath.name)
 for file in out.glob('*.pdf'):z.write(file,file.name)
print('done',target.resolve())

