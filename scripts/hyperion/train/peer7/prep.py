import sys,glob,pyarrow.parquet as pq
import types,pyarrow as pa
class Dataset:
    def __init__(self,t): self.t=t;self.column_names=t.column_names
    def __iter__(self): return iter(self.t.to_pylist())
    @staticmethod
    def from_list(rows): return Dataset(pa.Table.from_pylist(rows))
    def to_parquet(self,path): pq.write_table(self.t,path)
sys.modules["datasets"]=types.SimpleNamespace(Dataset=Dataset,get_dataset_config_names=None,load_dataset=None)
from pathlib import Path
repo=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(repo/'data'))
import prepare_macereason_math as m
root=glob.glob('/scratch/asalem/.cache/huggingface/hub/datasets--ahmedselhady--mAceReason-Math/snapshots/08f8*/data')[0]
m.get_dataset_config_names=lambda _:m.LANGUAGES
m.load_dataset=lambda _,name,split:m.Dataset(pq.read_table(f'{root}/{name}/{split}.parquet'))
from pathlib import Path
out=repo/'datasets/e4b-peer7'
out.mkdir(parents=True,exist_ok=True)
langs='en es zh te th sw ru'.split()
ds=m.convert_split('local','train',langs,None,None,None,max_groups=7500,seed=42,percentage=None)
ds.to_parquet(out/'train.parquet')
