from pathlib import Path
from types import SimpleNamespace as NS
import torch, torch.nn.functional as F
exec(Path('verl/peer2.py').read_text())
g=[1,1,1,2]; c=['es','es','en','en']; e={1:[0,1,2],2:[3]}
for i,correct,expected in [(0,True,1),(1,True,0),(2,True,None),(0,False,2),(3,True,None)]:
 assert choose_peer(i,correct,g,c,e)==expected
a,b=torch.nn.Linear(2,2),torch.nn.Linear(2,2)
with torch.no_grad():
 for step in range(1,6):
  a.weight.fill_(step)
  assert refresh(b,a,step)==(step%2==0)
  if step>=2: assert (b.weight==step-step%2).all()
s=Path('verl/trainer/ppo/core_algos.py').read_text()
exec('from __future__ import annotations\n'+s[s.index('def agg_loss('):s.index('@deprecated',s.index('def compute_self_distillation_loss('))])
m=Path("verl/utils/torch_functional.py").read_text()
exec(m[m.index("def masked_sum("):m.index("\ndef ",m.index("def masked_sum("))])
verl_F=NS(masked_sum=masked_sum)
cfg=NS(full_logit_distillation=True,distillation_topk=2,distillation_add_tail=True,is_clip=None)
x=torch.tensor([[[.6,.3,.1]]]*3).log().requires_grad_()
p=x.softmax(-1); q=torch.tensor([[[.2,.3,.5]]]*3)
mask=torch.ones(3,1)
loss,_=compute_self_distillation_loss(mask,mask,mask,cfg,student_topk_log_probs=p[:,:,:2].log(),teacher_topk_log_probs=q[:,:,:2].log(),self_distillation_mask=torch.tensor([1,1,0]),peer_success=torch.tensor([True,False,True]))
expect=((q[0]*(q[0]/p[0]).log()).sum()+(p[1]*(p[1]/q[1]).log()).sum())/2
torch.testing.assert_close(loss,expect)
torch.testing.assert_close(torch.autograd.grad(loss,x,retain_graph=True)[0],torch.autograd.grad(expect,x)[0])
print('peer routing, refresh, KL and gradient checks passed')
