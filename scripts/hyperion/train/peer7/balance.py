from pathlib import Path
DATA=Path(__file__).resolve().parents[4]/'datasets/e4b-peer7'
import pyarrow.parquet as pq,pyarrow as pa,re
import io
t=pq.read_table(io.BytesIO(open(DATA/'train.parquet','rb').read()),use_threads=False)
scores={}
for r in t.select(['parallel_id','prompt','language']).to_pylist():
 if r['language']=='en':
  s=r['prompt'][0]['content'].split('\n\n',1)[1]
  scores[r['parallel_id']]=len(s)+5*len(re.findall(r'[0-9]+|[+*=^/\\]',s))
if 'difficulty_proxy' not in t.column_names:
 t=t.append_column('difficulty_proxy',pa.array([scores[i] for i in t['parallel_id'].to_pylist()]))
 pq.write_table(t,DATA/'train.parquet')
print(len(scores),max(len(r[0]['content']) for r in t['prompt'].to_pylist()))
