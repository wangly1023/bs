from models import *
import pymupdf as pdf,math,csv,zipfile
from xml.sax.saxutils import escape
out=Path('../毕设模型图册');out.mkdir(exist_ok=True)
assets=Path('assets');assets.mkdir(exist_ok=True)
doc=pdf.open()
W,H=660,900
navy='#103554';blue='#07568D';muted='#45647B';ink='#233E54';line='#CCDCE5';teal='#086C67';rust='#A04646';violet='#5E4D91'
pal=[('#E5F3FC','#8AB6D4',blue),('#FCE5E4','#D29696','#873E4C'),('#ECE9FA','#A297CF',violet),('#DFF4F0','#6EB4AA',teal),('#F2F6F9','#B2C4D0',muted)]
fonts=[pdf.Font(fontfile='C:/Windows/Fonts/msyh'+x+'.ttc') for x in ['','bd']]
def col(x):return tuple(int(x[k:k+2],16)/255 for k in (1,3,5)) if x else None
def start():
 global p,svg
 p=doc.new_page(width=W,height=H);svg=[]
 for i,f in enumerate(fonts):p.insert_font(fontname='f'+str(i),fontbuffer=f.buffer)
def txt(x,y,s,sz=13,c=ink,b=0,align='l',limit=620):
 f=fonts[b];w=f.text_length(s,fontsize=sz)
 if w>limit:
  if limit/w<.86:print('shrink',s,limit/w)
  sz*=limit/w;w=limit
 x-=w*{'l':0,'c':.5,'r':1}[align]
 assert x>=0 and x+w<=W+.1,(s,x,x+w)
 y+=sz*.365
 for l in s:
  if not f.has_glyph(ord(l)):print('MISSING',l)
 p.insert_text((x,y),s,fontsize=sz,fontname='f'+str(b),color=col(c))
 svg.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{c}" font-size="{sz:.2f}" font-weight="{700 if b else 400}" textLength="{w:.2f}" lengthAdjust="spacingAndGlyphs">{escape(s)}</text>')
def rect(x,y,w,h,fill,edge=None,r=0,sw=1):
 p.draw_rect((x,y,x+w,y+h),color=col(edge),fill=col(fill),width=sw,radius=r/min(w,h) if r else None)
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{edge or "none"}" stroke-width="{sw}"/>')
def path(points,c='#798F9E',sw=1.35,arrow=False,dash=False):
 ps=list(points)
 if arrow:
  x,y=ps[-1];ps[-1]=(x,y-1)
 p.draw_polyline(ps,color=col(c),width=sw,lineJoin=1,dashes='[4 3] 0' if dash else None)
 coords=' '.join(f'{x},{y}' for x,y in ps)
 svg.append(f'<polyline points="{coords}" stroke="{c}" fill="none" stroke-linejoin="round" stroke-width="{sw}" stroke-dasharray="{"4 3" if dash else "none"}"/>')
 if arrow:
  x,y=points[-1]
  path([(x-4,y-5),(x,y),(x+4,y-5)],c,sw)
def arrow(x,y,z,u=None,mid=None):
 if u is None or u==x:path([(x,y),(x,z-3)],arrow=True)
 else:
  k=mid or (y+z)/2;path([(x,y),(x,k),(u,k),(u,z-3)],arrow=True)
def box(x,y,w,h,t,sub='',k=0,sz=15):
 a,e,c=pal[k];rect(x-w/2,y,w,h,a,e,min(h*.24,13),1.08)
 txt(x,y+h/2-(9 if sub else 0),t,sz,c,1,'c',w-13)
 if sub:txt(x,y+h/2+11,sub,12,ink,0,'c',w-13)
def head(left,right):
 txt(31,29,left,11,blue,1);txt(629,29,right,11,muted,0,'r')
 path([(31,47),(629,47)],line,1);rect(31,46,48,2,blue)
def footer(a,n):
 path([(31,857),(629,857)],line,1);txt(31,876,a,10.6,muted);txt(629,876,f'{n:02}   /   29',11,blue,1,'r')
def baseline(m):
 if m=='M0':
  steps=[('该州过去 8 周的新增住院人数','按时间排列，预测下一周',0),('取窗口最后一周','记本周实际新增住院人数为 Y(t)',0),('假设下一周人数保持不变','对应的预测对数增量为 0，无需训练',2),('下一周新增住院人数','预测值 = Y(t)',3)]
 elif m=='E':
  steps=[('该州过去 8 周的新增住院人数','只使用末周和两周前的观测',0),('取对数水平','u(t) = ln(1 + Y(t))，同理计算两周前的水平',0),('计算两周平均对数增长率','r(t) = (u(t) − u(t−2)) / 2',1),('沿用近期增速外推一步','预测对数水平 = u(t) + r(t)',2),('下一周新增住院人数','预测值 = max{0, exp(u(t) + r(t)) − 1}',3)]
 else:
  d=m=='Ridge-8'
  steps=[('该州过去 8 周的新增住院人数','每个窗口对应一个下周预测值',0),('构造八维对数向量 x','逐周计算 u = ln(1 + Y)，保留原对数尺度',0),('岭回归拟合'+('下一周对数增量' if d else '下一周对数水平'),'平方误差之和 + 权重平方和，截距不惩罚',1),('线性预测'+('并加回末周水平' if d else '直接给出下周水平'),'预测对数水平 = '+('u(t) + ' if d else '')+'w · x + b',2),('下一周新增住院人数','预测值 = max{0, exp(预测对数水平) − 1}',3)]
 h=82 if len(steps)==4 else 76
 for j,(a,b,k) in enumerate(steps):
  y=142+j*(558-h)/(len(steps)-1)
  if j:arrow(330,prev,y)
  box(330,y,405,h,a,b,k,17);prev=y+h
def neural(m,b,f,t):
 q=b!='GRU';l=b=='Qwen LoRA';d=t!='水平';z=f=='无'
 a={'增长 F':('近四周的增长特征 F','增速、增速变化、一步外推对数水平'),'二次 Q':('近四周的二次趋势 Q','拟合 a + bτ + cτ²/2，取 (a, b, c)'),'近三周 S':('近三周的对数水平 S','按时间顺序保留三个对数水平'),'恒零':('常量输入','标准化后三维输入均设为 0'),'仅末周':('仅提供末周对数水平','另两个分量置零'),'去增速变化':('去掉增速变化','用训练均值替换该项，保留其余两项'),'无':('不使用辅助特征','不训练辅助网络，保留相同接口宽度')}[f]
 x1,x2=180,480
 h=51 if q else 62; y0=112 if q else 126
 step=73 if q else 92
 y1=y0+step+6;y2=y1+step;y3=y2+step+4
 box(330,y0,370,h,'该州过去 8 周的新增住院人数','逐周计算对数水平 u = ln(1 + Y)')
 if d:
  end=622 if q else 536
  path([(515,y0+h/2),(633,y0+h/2),(633,end),(482,end),(482,end+16)],teal,1.4,True,True)
  txt(580,y0+h/2-13,'保留末周 u(t)',11.5,teal,1,'c')
 if not z and f!='恒零':arrow(406,y0+h,y1,x2)
 arrow(254 if not z and f!='恒零' else 330,y0+h,y1,x1)
 box(x1,y1,258,h,'八周对数序列','按训练期对数水平的均值和标准差缩放')
 box(x1,y2,258,h,'单层 GRU 编码器','取最后时刻的 64 维隐状态')
 arrow(x1,y1+h,y2)
 if not z:
  box(x2,y1,258,h,*a,1)
  box(x2,y2,258,h,'辅助网络 · 3 → 16 → 32','线性层 → ReLU → 线性层' if f=='恒零' else '逐列标准化后编码，隐层使用 ReLU',1)
  arrow(x2,y1+h,y2)
 else:
  box(x2,y1+12,258,h+step-12,'补入 32 维零向量','不使用辅助特征，不训练辅助网络',4)
 for x,xn in [(x1,260),(x2,400)]:arrow(x,y2+h,y3,xn)
 box(330,y3,350,h,'按特征维拼接','64 维序列表示 + 32 维'+('零向量' if z else '辅助表示')+' → 96 维',2)
 if q:
  y4=y3+76
  arrow(399,y3+h,y4,x2)
  box(x1,y4,258,50,'固定任务提示','分词与词嵌入 → 17 个文本 token',1)
  box(x2,y4,258,50,'线性投影 · 96 → 2048','形成 1 个连续数值 token')
  for x,xn in [(x1,250),(x2,410)]:arrow(x,y4+50,495,xn)
  box(330,495,410,45,'拼接为 18 × 2048 的输入序列','17 个提示 token 在前，数值 token 在末位',2)
  arrow(330,540,558)
  box(330,558,410,49,'Qwen3-1.7B · '+('LoRA 微调' if l else '冻结底座'),'最后 4 层的查询、值投影加入秩为 4 的适配器' if l else '读取末位隐状态，训练时底座权重保持不变',0)
  arrow(330,607,641)
  box(330,641,404,49,'末位表示 → 层归一化 → 线性回归', '反标准化得到对数增量，再加回末周水平 u(t)' if d else '反标准化得到下一周的对数水平',2)
  arrow(330,690,710)
  box(330,710,391,50,'下一周新增住院人数','预测值 = max{0, exp(预测对数水平) − 1}',3)
 else:
  arrow(330,y3+h,555)
  target={'水平':'反标准化得到下一周的对数水平','增量 D':'乘以增量标准差，加上增量均值和末周水平 u(t)','增量 R':'乘以水平标准差，再加回末周水平 u(t)'}[t]
  box(330,555,400,68,'层归一化 → 线性回归 → '+t,target,2)
  arrow(330,623,667)
  box(330,667,397,65,'下一周新增住院人数','预测值 = max{0, exp(预测对数水平) − 1}',3)

toc=[];files=[];links=[]
def savefig(name,come=True):
 name=f'{len(files)+1:02}_'+name
 files.append(name)
 (assets/(name+'.svg')).write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 900" width="1320" height="1800" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><rect width="660" height="900" fill="white"/>'+'\n'.join(svg)+'</svg>',encoding='utf8')
def atlas():
 for i,(m,b,f,t,pair,comment) in enumerate(models,1):
  start();group=groups[g(i)]
  if i in [1,4,12,16,22,25]:toc.append([1,group,i])
  toc.append([2,m+'  '+title(m,b,f,t),i])
  head(f'流感住院人数短期预测    /    图 {i:02}    ·    {group}','模型对比表   27    /    研究总结   28–29')
  txt(31,78,m,23,navy,1)
  sx=31+fonts[1].text_length(m,fontsize=23)+18
  txt(sx,79,title(m,b,f,t),17,blue,1,'l',624-sx)
  if i<=3 or i==16:baseline(m)
  else:neural(m,b,f,t)
  path([(31,777),(629,777)],line)
  mae,sd,rmse,*_=data[m]
  txt(31,798,'对照组    '+pair,12.8,navy,1)
  txt(629,798,'验证 MAE   '+mae+' 人      RMSE   '+rmse+' 人',12.4,teal,1,'r')
  txt(31,829,comment,13,ink,0,'l',598)
  footer('美国 10 州  ·  验证集 520 个州周  ·  '+('确定性模型评分一次' if sd=='--' else '随机种子 42、43、44 的指标均值'),i)
  savefig(m)
  links.extend([(i-1,(425,9,542,46),26),(i-1,(544,9,637,46),27)])
def comparison():
 start();head('流感住院人数短期预测    /    模型对比','验证期    2024.07.06 — 2025.06.28')
 txt(31,79,'26 种实验设置的结构与验证误差',22,navy,1)
 txt(31,113,'平均绝对误差（MAE）、均方根误差（RMSE）和 MAE 的种子间标准差（SD）均以人为单位。',11.8,muted)
 rect(30,136,600,28,navy)
 xs=[39,72,157,239,315,432,489,553,618]
 for j,v in enumerate(['图','模型','预测结构','输入 / 辅助','目标','MAE','SD','RMSE','对照组¹']):
  txt(xs[j],150,v,10.8,'#FFFFFF',1,'l' if j<5 else 'r')
 for i,(m,b,f,t,pair,note) in enumerate(models,1):
  y=164+(i-1)*22.4
  if i%2==0:rect(30,y,600,22.4,'#F2F7FA')
  if i in (4,12,16,22,25):path([(30,y),(630,y)],'#9EBBCF',.9)
  rect(30,y,2.6,22.4,[muted,blue,violet,'#A26549',teal,rust][g(i)])
  v=data[m]
  a=[f'{i:02}',m,{'八周岭回归':'岭回归','末周延续':'延续规则','一步指数外推':'指数外推'}.get(b,b),f,t,v[0],v[1].replace('--','—'),v[2],pair.split('、')[0]]
  for j,s in enumerate(a):
   txt(xs[j],y+11,s,10.8,teal if j==5 and i in [7,24] else blue if j==1 else muted if j in (0,6,8) else ink,int(j==1 or (j==5 and i in [7,24])),'l' if j<5 else 'r',[29,80,78,74,59,51,49,58,61][j])
  links.append((26,(30,y,630,y+22.4),i-1))
 txt(31,767,'¹ 列出一个优先对照。在图册 PDF 中点击任意模型行，可跳转到对应流程图。',11.1,muted)
 txt(31,789,'冻结 Qwen 和 LoRA 组均先用 GRU 编码。无分支组补 32 维零向量，恒零组保留可训练的辅助网络。',11.1,muted,0,'l',599)
 txt(31,811,'前三项和 Ridge-level 各评分一次。其余模型按种子 42、43、44 分别计算误差，再取均值。',11.1,muted)
 txt(31,833,'核心八组中 M2-D 的 MAE 最低。计入补充对照后，M2-Q-R 最低。两者均为同一验证季的结果。',11.1,teal,1,'l',600)
 footer('资料来源    研究方案第 5 章及附录 A、论文补充材料 S1–S2、逐条验证预测',27)
 savefig('模型对比表');toc.append([1,'26 种实验设置对比表',27])
def para(y,s,size=13,space=23,w=592,x=32,color=ink):
 buf=''
 for a in s:
  if fonts[0].text_length(buf+a,fontsize=size)>w and a not in '，。、“”）？！％':
   txt(x,y,buf,size,color);y+=space;buf=''
  buf+=a
 if buf:txt(x,y,buf,size,color)
 return y
def sec(y,i,s):
 txt(31,y,i,14,teal,1);txt(65,y,s,16.2,navy,1)
def overview():
 start();head('流感住院人数短期预测    /    研究总结','研究问题与方法    01 / 02')
 txt(31,82,'同样八周的历史，怎样利用增长信息？',22,navy,1)
 para(124,'两个州本周均新增住院 1,000 人，两周前分别为 500 人和 900 人。末周延续会给出相同的预测，但近期增速不同。若增长已经放缓，直接延续增速又可能高估。论文据此比较两种用法。')
 rect(31,199,598,86,'#EAF4FB',None,10)
 txt(48,223,'输入端',13,blue,1);txt(114,223,'把增速、增速变化和外推水平交给模型，帮助它区分不同轨迹。',12.5)
 txt(48,258,'输出端',13,teal,1);txt(114,258,'保留本周对数水平，只学习下周相对本周的变化，再还原为人数。',12.5)
 sec(321,'01','按州构造一步预测任务')
 para(354,'使用 CDC FluSight 的十州流感新增住院人数快照。每州用前八周预测第九周。按目标周划分训练集（1,180 个州周）和验证集（520 个州周）。验证时滚动更新观测，模型权重固定。')
 sec(442,'02','从 SIR 早期指数近似推导局部增长特征')
 para(474,'若易感人数变化缓慢，感染人数可近似呈指数变化。把这一思路用于全季各时点，令 u(t) = ln(1 + Y(t))。用最近四周计算增长向量 F，三个分量依次为')
 txt(330,532,'r(t) = [u(t) − u(t−2)] / 2       Δr(t) = r(t) − r(t−1)       max{0, u(t) + r(t)}',13.1,blue,1,'c')
 para(567,'在固定住院比例、无延迟、常参数且有关区间内有效再生数至少为 1/2 等条件下，由发生率的对数凹性得到周均值的一步外推上界。该结论不直接约束实际住院计数。')
 sec(636,'03','用八组配对实验分开比较输入、输出与网络结构')
 para(669,'核心实验交叉改变三项设置。结构选普通 GRU 或 GRU 接冻结 Qwen，辅助输入选无分支或 F，目标选对数水平或增量 D。Qwen 读入统一的任务提示和一个连续数值 token，再由回归头输出标量。所有组均未引入外部实时文本。')
 para(753,'令 d = u(t+1) − u(t)。水平组学习标准化的 u(t+1)，D 组学习按增量均值与标准差标准化的 d。补充 R 组学习 d 除以水平标准差，检查误差缩放能否解释改善。',12.6,22)
 txt(31,831,'训练期为 2022.04.02 至 2024.06.29。独立测试集保持封存。',11.4,teal,1)
 footer('研究依据    论文初稿第 1–4 章、最新版研究方案第 2–4 章',28)
 toc.append([1,'研究总结',28]);toc.append([2,'研究问题与方法',28])
def results():
 start();head('流感住院人数短期预测    /    研究总结','主要发现与局限    02 / 02')
 txt(31,82,'预测对数增量，四组验证误差均降低',22,navy,1)
 para(122,'同一结构下，四对核心网络改用对数增量后，验证 MAE 均降低。加入增长分支的效果则随结构和目标变化。下图中每条线连接同一输入和结构的两种目标。',12.8)
 for x,c,label in [(410,teal,'增量 D'),(525,blue,'水平')]:
  rect(x,174,10,10,c,None,4);txt(x+17,179,label,11.5,c,1)
 for i,(m,name) in enumerate(zip(['M1','M2','M3','M4'],['GRU · 无分支','GRU · 增长 F','冻结 Qwen · 无分支','冻结 Qwen · 增长 F'])):
  y=210+32*i
  txt(31,y,name,12,ink,1)
  a,b=[float(data[k][0]) for k in [m+'-D',m]]
  x1,x2=[226+(v-95)*7.5 for v in (a,b)]
  path([(x1,y),(x2,y)],'#B8CCD7',3)
  for x,c,v,dx,al in [(x1,teal,a,-11,'r'),(x2,blue,b,11,'l')]:
   rect(x-5,y-5,10,10,c,None,4.9);txt(x+dx,y,f'{v:.2f}',12,c,1,al)
 txt(31,337,'验证 MAE（人）。冻结 Qwen 的水平组和增量组跨设备运行，差值含实现差异。',11,muted)
 sec(380,'01','增长特征在哪些结构中有用？')
 para(413,'普通 GRU 加入 F 后，水平组少错 21.38 人，增量组少错 4.05 人。冻结 Qwen 的原主比较 M4 对 M3 反而多错 1.38 人，三个种子中两次改善、一次退步。增量组 M4-D 相比 M3-D 多错 2.12 人，三个种子均退步。没有证据表明 F 能稳定改善冻结 Qwen。',12.6,22)
 sec(496,'02','为什么增量预测的改善集中在高水平窗口？')
 para(528,'固定层归一化回归头的标准化输出有界。直接预测水平时，还原范围固定。增量预测把末周水平加回，范围随当前观测平移。这可以解释高位低估为何可能缓解，但不能证明模型已触及理论上界。',12.6,22)
 para(605,'在十种子 M1-D 对 M1 的比较中，80 个州周的末周人数超过本州训练窗口末周最大值，贡献人数 MAE 净降幅的 92.1%。改看对数误差后占 64.1%。其余 440 个州周的平均绝对误差也降低了 4.77 人。',12.6,22)
 sec(688,'03','哪些结论还不能下？')
 para(721,'M4-D 的 MAE 比 M2-D 高 2.93 人。接入大模型同时改变投影与读出，无法分离预训练的贡献。在 89 个仍在增长但增速放缓的州周，M2-D 比 M1-D 多错 10.88 人，方向与全季相反。单季验证还用于早停，超阈值分析属于事后探索，尚未验证跨季泛化。',12.6,22)
 path([(31,795),(629,795)],line)
 txt(31,813,'复核说明    方案内 79,040 条预测与本地补齐的 4,680 条预测合计 83,720 条，包含扩展种子。',10.8,muted)
 txt(31,834,'差值按未舍入结果计算。十种子为 42–51，已包含主表的三个种子。没有重新训练或使用测试数据。',10.8,muted)
 footer('研究依据    论文初稿第 5–6 章、补充材料 S1–S6、Qwen_D/results/validation.csv',29)
 toc.append([2,'主要发现与局限',29])
atlas();comparison();overview();results()
for src,area,dest in links:doc[src].insert_link(dict(kind=pdf.LINK_GOTO,from_=pdf.Rect(area),page=dest,to=pdf.Point(0,0),**{'from':pdf.Rect(area)}))
doc.set_toc(toc)
doc.set_metadata({'title':'流感住院人数短期预测｜26 组模型流程图、对比表与研究总结','subject':'八周历史 · 一周预测 · 验证季分析'})
doc.subset_fonts()
target=out/'流感住院预测_26组模型图册与研究总结.pdf'
doc.save(target,garbage=4,deflate=True);doc.close()
csvpath=assets/'27_模型对比表.csv'
with csvpath.open('w',encoding='utf-8-sig',newline='') as ff:
 w=csv.writer(ff);w.writerow(['图号','实验组别','模型','结构（Qwen前均接GRU）','输入或辅助特征','目标或规则','验证MAE（人）','MAE种子间SD（人）','RMSE（人）','A 增长未放缓 MAE','B 增长放缓 MAE','C 非增长 MAE','建议对照','说明'])
 for i,(m,b,f,t,pair,note) in enumerate(models,1):w.writerow([i,groups[g(i)],m,b,f,t,*data[m],pair,note])
doc=pdf.open(target)
assert len(doc)==29 and len(doc[26].get_links())==26
for i,p in enumerate(doc):
 if i<26:assert models[i][0] in p.get_text()
 if i<27:p.get_pixmap(matrix=pdf.Matrix(3,3)).save(assets/(files[i]+'.png'))
 if i in [2,3,6,10,23,25,26,27,28]:p.get_pixmap().save(f'p{i+1}.png')
with zipfile.ZipFile(out/'流感住院预测_26张流程图与对比表.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in files:
  for ext in ['svg','png']:z.write(assets/(name+'.'+ext),ext.upper()+'/'+name+'.'+ext)
 z.write(csvpath,csvpath.name)
print('done',target.resolve())
