from pathlib import Path
import pymupdf as pdf,zipfile,csv,xml.etree.ElementTree as ET,io
base=Path('../generated')
doc=pdf.open(next(base.glob('*模型图册*.pdf')))
names='M0 E Ridge-8 M1 M2 M2-Q M1-D M2-D M2-Q-D M3 M4 M4-Q M3-D M4-D M4-Q-D'.split()
assert len(doc)==18 and [l['page'] for l in doc[15].get_links()]==list(range(15))
for i,m in enumerate(names):
 p=doc[i]
 assert [l['page'] for l in p.get_links()]==[15,16]
 assert m in p.get_text()
 assert ('保留末周' in p.get_text())==m.endswith('-D')
assert len(pdf.open(next(base.glob('*内容总结.pdf'))))==2
with zipfile.ZipFile(next(base.glob('*.zip'))) as z:
 assert z.testzip() is None and len(z.namelist())==35
 for n in z.namelist():
  if n.endswith('.svg'):
   q=ET.fromstring(z.read(n))
   txt=''.join(q.itertext())
   assert '下一周新增住院人数' in txt or '对比' in n
  if n.endswith('.csv'):
   rows=list(csv.reader(io.StringIO(z.read(n).decode('utf-8-sig'))))
   assert [r[2] for r in rows[1:]]==names
  if n.endswith('png'):
   pix=pdf.Pixmap(z.read(n))
   assert pix.width>1250 and pix.height>1700
   if n.startswith('PNG/16'):continue
   for x in [0,pix.width-1]:
    assert all(pix.pixel(x,y)==(255,255,255) for y in range(pix.height))
   for y in [0,pix.height-1]:
    assert all(pix.pixel(x,y)==(255,255,255) for x in range(pix.width))
print('15 diagrams, PDF links, CSV, PNG borders and SVG checked')
print([x.name for x in base.iterdir()])
