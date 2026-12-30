from pathlib import Path
DATA=Path(__file__).resolve().parents[4]/'datasets/e4b-peer7'
import pyarrow.parquet as pq,io,random,statistics,types,textwrap,collections
def read(name,cols):return pq.read_table(io.BytesIO(open(DATA/(name+'.parquet'),'rb').read()),columns=cols).to_pydict()
t=read('train',['parallel_id','language','difficulty_proxy'])
g=collections.defaultdict(list)
for i,k in enumerate(t['parallel_id']):g[k].append(i)
assert all(set(t['language'][i] for i in v)==set('en es zh te th sw ru'.split()) for v in g.values())
s=open(Path(__file__).resolve().parent/'verl/experimental/dataset/sampler.py').read()
exec(textwrap.dedent(s[s.index('    def _make_batches'):s.index('    def __iter__',s.index('    def _make_batches'))]))
b=_make_batches(types.SimpleNamespace(groups=list(g.values()),seed=42,batch_size=224,scores=t['difficulty_proxy']),0)
assert len(b)==235 and len(set(sum(b,[])))==52500
assert all(len(x)==224 and len({t['parallel_id'][i] for i in x})==32 for x in b)
v=read('test',['language','parallel_id'])
assert not set(g).intersection(v['parallel_id'])
print(collections.Counter(v['language']))
a=[statistics.mean(t['difficulty_proxy'][i] for i in x) for x in b]
print(len(b),min(a),statistics.mean(a),max(a))
