from pathlib import Path
import torch
from verl import DataProto
def run(trainer,batch):
    root=Path(__file__).resolve().parent
    x=torch.load(root/'4sdpo-batch.pt',map_location='cpu',weights_only=True)
    y={k:v[::4].repeat(4,1) for k,v in x.items()}
    for label in ('before','after'):
        b=DataProto.from_dict(tensors={k:v.clone() for k,v in y.items()})
        b.meta_info.update(batch.meta_info)
        lp=trainer._compute_old_log_prob(b)[0].batch['old_log_probs'].cpu()
        torch.save(lp,root/(label+'.pt'))
        for rank in range(4):
            sl=slice(rank*6,rank*6+6)
            m=y['response_mask'][sl].bool()
            diff=(lp[sl].exp()-y['rollout_log_probs'][sl].exp()).abs()
            print('RANK_PROBE',label,rank,'vs rollout',diff[m].mean().item(),'vs rank0',(lp[sl].exp()-lp[:6].exp()).abs()[m].mean().item(),flush=True)
    torch.save(lp,root/'4sdpo-on-4sdpo.pt')
