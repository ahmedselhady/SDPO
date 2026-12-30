from pathlib import Path
import torch
root=Path(__file__).resolve().parent
def report(label,x,lp):
    mask=x['response_mask'].bool()
    diff=(x['rollout_log_probs'].float().exp()-lp.float().exp()).abs()
    assert torch.isfinite(diff[mask]).all()
    print('PROBE',label,'mean',diff[mask].mean().item(),'by sequence', [round(v,5) for v in ((diff*mask).sum(1)/mask.sum(1)).tolist()],flush=True)
    for i,j in [(0,1),(1,32),(32,256),(256,512),(512,1024),(1024,2048),(2048,4096)]:
        a=diff[:,i:j][mask[:,i:j]]
        if a.numel(): print('PROBE',label,i,j,len(a),a.mean().item(),flush=True)
    torch.save(lp,root/(label+'.pt'))
def run(trainer,batch):
    cfg=trainer.config
    label=str(cfg.trainer.n_gpus_per_node)+cfg.actor_rollout_ref.actor.policy_loss.loss_mode
    keys=['input_ids','attention_mask','position_ids','responses','response_mask','rollout_log_probs']
    x={k:batch.batch[k].cpu().clone() for k in keys}
    torch.save(x,root/(label+'-batch.pt'))
    from verl import DataProto
    for name in dict.fromkeys([label,'4sdpo']):
        y=torch.load(root/(name+'-batch.pt'),map_location='cpu',weights_only=True)
        b=DataProto.from_dict(tensors=y)
        b.meta_info.update(batch.meta_info)
        lp=trainer._compute_old_log_prob(b)[0].batch['old_log_probs'].cpu()
        report(label+'-on-'+name,y,lp)
if __name__=='__main__':
    from transformers import Gemma4ForConditionalGeneration
    model=Gemma4ForConditionalGeneration.from_pretrained('google/gemma-4-E4B-it',local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    with torch.inference_mode():
        for path in sorted(root.glob('*-batch.pt')):
            x=torch.load(path,map_location='cpu',weights_only=True)
            out=torch.zeros_like(x['rollout_log_probs'],dtype=torch.float32)
            for i,ids in enumerate(x['input_ids']):
                tokens=ids[x['attention_mask'][i].bool()].cuda()[None]
                n=int(x['response_mask'][i].sum())
                assert torch.equal(tokens[0,-n:].cpu(),x['responses'][i,:n])
                logits=model(input_ids=tokens,use_cache=False,logits_to_keep=n+1).logits[0,:-1]
                for j in range(0,n,128):
                    z=logits[j:j+128].float()
                    out[i,j:j+len(z)]=z.log_softmax(-1).gather(1,tokens[0,-n:][j:j+128,None]).flatten().cpu()
            report('hf-on-'+path.stem.split('-')[0],x,out)
            for actor in sorted(root.glob('*-on-'+path.stem.split('-')[0]+'.pt')):
                if actor.name.startswith('hf-'):
                    continue
                lp=torch.load(actor,map_location='cpu',weights_only=True)
                m=x['response_mask'].bool()
                delta=(out.float().exp()-lp.float().exp()).abs()
                print('PROBE HF vs',actor.name,'mean',delta[m].mean().item(),'first token',delta[:,0].mean().item(),flush=True)
