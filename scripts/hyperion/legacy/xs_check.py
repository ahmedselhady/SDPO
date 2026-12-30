from pathlib import Path
import torch, numpy as np, pyarrow.parquet as pq
from omegaconf import OmegaConf
from collections import Counter
from verl import DataProto
from verl.experimental.dataset.sampler import ParallelGroupBatchSampler
from verl.workers.reward_manager.naive import NaiveRewardManager
from verl.utils.model import get_generation_config
p=next(Path('checkpoints').glob('XSDPO*4gpu*1k*n16*'),None) or next(Path('checkpoints').glob('XSDPO*4gpu*1000x6-n16*'))
class Data:
 dataframe=pq.read_table(p/'data/train.parquet',columns=['parallel_id','language']).to_pandas()
 def __len__(self):return len(self.dataframe)
data=Data()
c=OmegaConf.create(dict(train_batch_size=48,parallel_group_batching={},seed=42))
s=ParallelGroupBatchSampler(data,c)
b=list(s)
assert len(b)==125 and len(set(sum(b,[])))==6000
assert b==list(ParallelGroupBatchSampler(data,c)) and b!=list(s)
for batch in b:
 rows=data.dataframe.iloc[batch]
 assert sorted(Counter(rows.parallel_id).values())==[6]*8 and sorted(Counter(rows.language).values())==[8]*6
print('125 complete shuffled batches',sorted(i//6 for i in b[0])[::6])
class Tokenizer:
 eos_token_id=1
 def decode(self,*a,**kw):return r'\boxed{42}'
ids=get_generation_config(str(p/'global_step_100/actor/huggingface')).eos_token_id
m=NaiveRewardManager(Tokenizer(),0,eos_token_ids=ids)
d=DataProto.from_dict(tensors={'prompts':torch.ones(4,1,dtype=torch.long),'responses':torch.tensor([[8,1],[8,106],[8,50],[8,9]]),'attention_mask':torch.ones(4,3,dtype=torch.long)},non_tensors={'data_source':np.array(['macereason_math']*4,dtype=object),'reward_model':np.array([{'ground_truth':'42'}]*4,dtype=object),'extra_info':np.array([{}]*4,dtype=object)})
x=m(d)['reward_extra_info']
print(ids,x)
assert x['truncated']==[0,0,0,1] and x['sdpo_reference_eligible']==[True,True,True,False]
