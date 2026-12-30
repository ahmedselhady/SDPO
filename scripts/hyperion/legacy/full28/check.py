import random,logging,glob,pathlib
import pyarrow.parquet as pq
for f in ['workers/actor/dp_actor','trainer/ppo/ray_trainer','experimental/dataset/sampler']:
 s=pathlib.Path('verl/'+f+'.py').read_text();compile(s,f,'exec')
exec('from __future__ import annotations\nclass ParallelGroupBatchSampler:'+s.split('class ParallelGroupBatchSampler')[1].split(':',1)[1])
logger=logging.getLogger()
class Config(dict):train_batch_size=256;parallel_group_batching={}
t=pq.read_table(glob.glob('../../checkpoints/*224154/data/train.parquet')[0])
class Data:
 dataframe=t
 def __len__(self):return len(t)
b=ParallelGroupBatchSampler(Data(),Config(seed=42))
for epoch in range(3):
 batches=list(b);assert len(batches)==23 and len(set(sum(batches,[])))==23*256
 for rows in batches:
  assert len(rows)==256
  assert len({t['parallel_id'][i].as_py() for i in rows if t['language'][i].as_py()=='en'})==43
print('OK')
