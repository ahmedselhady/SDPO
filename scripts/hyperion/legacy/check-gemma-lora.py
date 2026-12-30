import torch,glob,transformers,runpy
from peft import get_peft_model,LoraConfig
from safetensors import safe_open
print(transformers.__file__,flush=True)
path=glob.glob('/scratch/asalem/.cache/huggingface/hub/models--google--gemma-4-12B-it/snapshots/*')[0]
cfg=transformers.AutoConfig.from_pretrained(path)
roll=runpy.run_path('verl/utils/gemma4_rollout.py')['rollout_weights']
with torch.device("meta"):
 model=transformers.Gemma4UnifiedForConditionalGeneration(cfg)
 lora=LoraConfig(r=32,lora_alpha=64,task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
 model=get_peft_model(model,lora)
 model.print_trainable_parameters()
 state=dict(roll(model.state_dict(),lambda x:x,lora))
with safe_open(path+'/model.safetensors',framework='pt') as f:
 print('missing',list(set(f.keys())-state.keys())[:10],'extra',list(state.keys()-set(f.keys()))[:10])
 for k in f.keys(): assert list(state[k].shape)==f.get_slice(k).get_shape(),k
 print('verified',len(f.keys()))
