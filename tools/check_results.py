from pathlib import Path
import hashlib,csv,json,collections
root=Path(__file__).resolve().parents[1]
p=root/'experiments/cross_model'
def read(f):
 with f.open(encoding='utf-8-sig',newline='') as handle:return list(csv.DictReader(handle))
a=p/'paper_comparison'
for line in (a/'SHA256SUMS').read_text().splitlines():
 sha,file=line.split(None,1)
 assert hashlib.sha256((a/file).read_bytes()).hexdigest()==sha,file
print('paper suite hashes OK')
for z in ['token','same_cap','mix']:
 t=read(a/'results'/z/'summary.csv')
 print(z,len(t))
t=p/'results'
key=lambda r:(r['model'],r['dataset'],r['budget'],r['policy'])
sums=[]
for path in sorted(t.glob('**/full/summary.csv')):
 folder=path.parent
 c=json.loads((folder/'config.json').read_text())
 model=c['params']['model']
 print(model,path,c['logical_calls'])
 s=read(path)
 assert len(s)==39
 data='gsm8k' if s[0]['dataset']=='gsm' else 'math500_integer_pilot'
 gold={r['id']:str(r['answer']) for r in map(json.loads,open((root/'data')/(data+'.jsonl'))) if r['split']=='test'}
 rows=read(folder/'predictions.csv')
 groups=collections.defaultdict(list);bp=collections.Counter()
 for r in rows:
  assert int(r['correct'])==int(gold[r['id']]==r['answer'])
  groups[r['budget'],r['policy']].append(r)
  bp[r['budget'],r['policy'],r['batch']]+=int(r['generated'])
 assert len(groups)==39
 for x in s:
  rr=groups[x['budget'],x['policy']]
  assert len(rr)==len(gold)==int(x['n']) and {r['id'] for r in rr}==set(gold)
  for col in ['correct','generated','inputs','retried','fix','loss','ms']:
   assert sum(int(r[col]) for r in rr)==int(x[col]),col
  assert abs(float(x['accuracy'])-int(x['correct'])/len(rr))<1e-8
  sums.append(dict(model=model,**x))
 for b in read(folder/'batches.csv'):
  assert bp.pop((b['budget'],b['policy'],b['batch']))==int(b['used'])<=int(b['limit'])==int(b['budget'])*int(b['n'])
 assert not bp
assert len(sums)==234
print('Full prediction rows',sum(int(x['n']) for x in sums))
assert hashlib.sha256(json.dumps(sorted(sums,key=key),sort_keys=True).encode()).hexdigest() == 'a0780375e3dec984fb1cc6a742ae5ffc91d80a0fd2061c6f8eb103bf83d70563'
with (root/'report/All_models_new_DS.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(sums[0]))
 writer.writeheader()
 writer.writerows(sums)
print('All 234 summary rows match. Wrote report/All_models_new_DS.csv')
