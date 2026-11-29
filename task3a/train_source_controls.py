"""Task 3(a) training with the AP and RadioFlow source-field controls.

``--stop`` may run through the scheduled 5000 updates. Validation prior loss is
recorded every 250 steps and at the final step.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import torch
import torch.distributed as dist
from batching import indices_for, ot_validation_slices
from checkpoint import record_and_select
from dataset import QueryLoader,training_targets
from task3a_models import (
    DEFAULT_RADIOFLOW_ROOT, RADIOFLOW_FILES, SOURCES, VARIANTS,
    SourceField, build_model, model_condition, resolve_source,
)
from vendor.model.matern_source import path_triplet
from training.complex_grad_scaler import ComplexGradScaler
from training.detail_losses import detail_components
from training.ema import ModelEMA
from training.optimization import OptimizerStepScheduler

LEGACY_TRAIN_SHA256 = '3a5bdf45022b4c52990b84120ede01add57e9fb6c57be55f403a96dbebc30609'
STOP=False
def request_stop(*_):
    global STOP
    STOP=True

def seed_for(*values):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,values)).encode()).digest()[:8],'big')%(2**63-1)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()

def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def state_sha(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def sync_gradients(model):
    values=[]
    for p in model.parameters():
        if p.grad is None: p.grad=torch.zeros_like(p)
        values.append(torch.view_as_real(p.grad) if p.grad.is_complex() else p.grad)
    # Gloo communicates CPU tensors; model evaluation/backprop remain on GPU.
    # This avoids an NCCL/driver mismatch without modifying the server setup.
    flat=torch.cat([v.reshape(-1).double() for v in values]).cpu()
    dist.all_reduce(flat,op=dist.ReduceOp.SUM)
    offset=0
    for value in values:
        value.copy_(flat[offset:offset+value.numel()].view_as(value).to(value.device));offset+=value.numel()

def cpu_all_reduce(value):
    host=value.detach().cpu()
    dist.all_reduce(host,op=dist.ReduceOp.SUM)
    return host.to(value.device)

def save(out,model,optim,scaler,scheduler,step,identity,ema=None):
    rank=dist.get_rank(); hashes=[None]*dist.get_world_size()
    dist.all_gather_object(hashes,state_sha(model))
    if len(set(hashes))!=1: raise RuntimeError('model ranks diverged')
    saved=[None]
    if rank==0:
        committed=out/'committed.json'
        prev=json.loads(committed.read_text()) if committed.exists() else {'slot':1}
        slot=1-prev['slot'];path=out/f'checkpoint_{slot}.pt';temp=path.with_suffix('.pt.tmp')
        snapshot=dict(model=model.state_dict(),optim=optim.state_dict(),scaler=scaler.state_dict(),
                      scheduler=scheduler.state_dict(),step=step,identity=identity)
        if ema is not None:
            snapshot['ema']=ema.ema_model.state_dict()
        torch.save(snapshot,temp)
        with temp.open('rb') as f: os.fsync(f.fileno())
        os.replace(temp,path)
        atomic(committed,dict(step=step,slot=slot,path=path.name,sha256=sha(path),
                              model_sha256=hashes[0],timestamp=time.time()))
        saved[0]=path.name
    dist.broadcast_object_list(saved,src=0)
    dist.barrier()
    return saved[0]

def load_batch(loader, dataset, records, input_device, device):
    queries = [item['query'] for item in records]
    condition, _ = loader.inputs(queries, input_device, arm='A')
    target, mask = training_targets(dataset, records, input_device)
    return queries, condition.to(device), target.to(device), mask.to(device)


def validation_prior_loss(model,source,loader,dataset,records,device,step,local_batch,pairing,micro_batch,input_device,variant):
    model.eval()
    rank,world=dist.get_rank(),dist.get_world_size()
    numerator=torch.zeros((),device=device,dtype=torch.float64)
    count=torch.zeros((),device=device,dtype=torch.float64)
    def score(batch, tag, how):
        if not batch: return
        queries,condition,target,mask=load_batch(loader,dataset,batch,input_device,device)
        meta=[{'scene_id':query['scene']+'|val','steering_deg':query['angle']} for query in queries]
        t=torch.rand(len(batch),generator=torch.Generator(device=device).manual_seed(
            seed_for(42,'val-time',step,rank,tag)),device=device)
        z=source.sample(condition,meta,namespace=f'val-{step}')
        condition=model_condition(variant,condition)
        if how=='global':
            from ot_pair import reorder_noise
            z=reorder_noise(z,target,mask)
        elif how=='local':
            from ot_pair import noise_permutation
            z=z[noise_permutation(z,target,mask)]
        elif how!='none':
            raise ValueError(how)
        xt,velocity=path_triplet(z,target,t)
        fm_sum=torch.zeros((),device=device,dtype=torch.float64)
        fm_count=torch.zeros((),device=device,dtype=torch.float64)
        for start in range(0,len(batch),micro_batch):
            chunk=slice(start,start+micro_batch)
            prediction=model(image=condition[chunk],x=xt[chunk],step=t[chunk])
            value,support=detail_components(
                prediction,velocity[chunk],mask[chunk],include_detail=False)['fm']
            fm_sum=fm_sum+value.double()
            fm_count=fm_count+support.double()
        return fm_sum,fm_count
    with torch.no_grad():
        if pairing=='independent':
            shard=records[rank::world]
            for start in range(0,len(shard),local_batch):
                scored=score(shard[start:start+local_batch], start, 'none')
                if scored is not None:
                    numerator=numerator+scored[0]; count=count+scored[1]
        elif pairing=='ot':
            for start, stop, gathered in ot_validation_slices(len(records), world, local_batch*world):
                chunk=records[start:stop]
                if gathered:
                    n=len(chunk)//world
                    scored=score(chunk[rank*n:(rank+1)*n], start, 'global')
                elif rank==0:
                    scored=score(chunk, f'tail-{start}', 'local' if len(chunk)>1 else 'none')
                else:
                    scored=None
                if scored is not None:
                    numerator=numerator+scored[0]; count=count+scored[1]
        else:
            raise ValueError(pairing)
    numerator=cpu_all_reduce(numerator)
    count=cpu_all_reduce(count)
    model.train()
    if count.item()<=0: raise RuntimeError('empty validation support')
    return (numerator/count).item()

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--stop',type=int,required=True)
    p.add_argument('--variant',default='AP',choices=VARIANTS)
    p.add_argument('--source',choices=SOURCES,
                   help='Default: multiscale Matérn for AP/B, white Gaussian for RadioFlow')
    p.add_argument('--radioflow-root',type=Path,default=DEFAULT_RADIOFLOW_ROOT)
    p.add_argument('--pairing',default='independent',choices=('independent','ot'))
    p.add_argument('--micro-batch',type=int,
                   help='Per-GPU forward chunk; keep the same global batch and pairing')
    p.add_argument('--cpu-inputs',action='store_true',
                   help='Interpolate and prepare inputs and targets on CPU before copying to GPU')
    a=p.parse_args()
    try:
        source_name=resolve_source(a.variant,a.source,a.pairing)
    except ValueError as error:
        p.error(str(error))
    if a.stop<1 or a.stop>5000: raise ValueError('stop must lie in 1..5000')
    rank,world,local=(int(os.environ[k]) for k in ('RANK','WORLD_SIZE','LOCAL_RANK'))
    if 128%world: raise ValueError('global batch 128 must be divisible by world size')
    local_batch=128//world
    micro_batch=local_batch if a.micro_batch is None else a.micro_batch
    if not 1<=micro_batch<=local_batch:
        p.error(f'--micro-batch must be between 1 and {local_batch}')
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(2)
    input_device=torch.device('cpu') if a.cpu_inputs else device
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('gloo',timeout=timedelta(minutes=20))
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(a.manifest.read_text()); loader=QueryLoader(a.dataset)
    model=build_model(a.variant,a.seed,a.radioflow_root).to(device)
    ema=ModelEMA(model,decay=.999) if a.variant=='radioflow' else None
    optim=torch.optim.AdamW(model.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=1e-5,foreach=False)
    scaler=ComplexGradScaler('cuda');scheduler=OptimizerStepScheduler(optim,total_steps=5000,warmup_steps=500)
    identity={'seed':a.seed,'manifest_sha256':sha(a.manifest),'arm':'A','variant':a.variant,'pairing':a.pairing,'global_batch':128,
              'world_size':world,'local_batch':local_batch,'backend':'gloo_cpu_reduce',
              'total_steps':5000,'plan':
              '340a447165bc3dc421efcfc78b693864c977b2b01fb301a939dce7700d25ab04',
              'train_source_sha256':sha(__file__),'dataset_source_sha256':sha(Path(__file__).with_name('dataset.py'))}
    if source_name!='MS':
        identity['source']=source_name
        identity['source_model_sha256']=sha(Path(__file__).with_name('task3a_models.py'))
    if a.variant=='radioflow':
        identity['radioflow_code_sha256']={name:sha(a.radioflow_root/name) for name in RADIOFLOW_FILES}
    if micro_batch!=local_batch:
        identity['micro_batch']=micro_batch
    if a.cpu_inputs:
        identity['input_device']='cpu'
    start=0;committed=a.out/'committed.json'
    if committed.exists():
        record=json.loads(committed.read_text());path=a.out/record['path']
        if sha(path)!=record['sha256']:raise RuntimeError('checkpoint checksum mismatch')
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if ck['identity']!=identity:
            legacy=dict(identity,train_source_sha256=LEGACY_TRAIN_SHA256)
            pilot=dict(identity,train_source_sha256=sha(Path(__file__).with_name('train_a_gloo.py')))
            if source_name=='MS' and ck['identity']==legacy:
                origin='train_a_full.py before source selection'
            elif source_name=='MS' and ck['identity']==pilot and ck['step']==200:
                origin='train_a_gloo.py'
            else:
                raise RuntimeError('checkpoint identity does not match this training configuration')
            if rank==0:atomic(a.out/'migration.json',{'from':origin,'step':ck['step'],
                'checkpoint_sha256':record['sha256'],'old_source_sha256':ck['identity']['train_source_sha256'],
                'new_source_sha256':identity['train_source_sha256']})
        model.load_state_dict(ck['model']);optim.load_state_dict(ck['optim'])
        if ema is not None:
            ema.ema_model.load_state_dict(ck['ema'])
        scaler.load_state_dict(ck['scaler']);scheduler.load_state_dict(ck['scheduler']);start=ck['step']
        if state_sha(model)!=record['model_sha256']:raise RuntimeError('model resume mismatch')
        if start>=a.stop: raise ValueError('stop does not advance the committed step')
        del ck
    source=SourceField(source_name,a.seed)
    specification=source.specification()
    include_detail=a.variant!='radioflow'
    loss_keys=('fm','haar1','haar2') if include_detail else ('fm',)
    loss_weights=(1.,.05,.05) if include_detail else (1.,)
    if rank==0:
        atomic(a.out/'identity.json',identity)
        atomic(a.out/'source.json',{'source':source_name,'pairing':a.pairing,'specification':specification})
        print(json.dumps({'phase':'ready','step':start,'parameters':sum(x.numel() for x in model.parameters()),
                          'world_size':world,'local_batch':local_batch,'micro_batch':micro_batch,
                          'input_device':input_device.type,'source_extent':specification.get('embedding_size')}),flush=True)
    step=start;overflow=0;starttime=time.time()
    while step<a.stop:
        tick=time.time();all_indices=indices_for(manifest,a.seed,step)
        idx=all_indices[rank*local_batch:(rank+1)*local_batch]
        records=[manifest[i] for i in idx]
        queries,condition,target,mask=load_batch(loader,a.dataset,records,input_device,device)
        meta=[{'scene_id':q['scene']+'|slot'+str(rank*local_batch+j),'steering_deg':q['angle']} for j,q in enumerate(queries)]
        t=torch.rand(local_batch,generator=torch.Generator(device=device).manual_seed(seed_for(a.seed,'time',step,rank)),device=device)
        zeros=torch.zeros_like(target)
        mask_terms=detail_components(zeros,zeros,mask,include_detail=include_detail)
        counts=cpu_all_reduce(torch.stack([mask_terms[key][1] for key in loss_keys]).double())
        if (counts<=0).any():raise RuntimeError('empty mask support')
        optim.zero_grad(set_to_none=True)
        z=source.sample(condition,meta,namespace='train-update-'+str(step))
        condition=model_condition(a.variant,condition)
        if a.pairing=='ot':
            from ot_pair import reorder_noise
            z=reorder_noise(z,target,mask)
        xt,velocity=path_triplet(z,target,t)
        # Pair and normalize the original global batch before accumulating gradients.
        totals=torch.zeros(len(loss_keys),device=device,dtype=torch.float64)
        for start in range(0,local_batch,micro_batch):
            chunk=slice(start,start+micro_batch)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(image=condition[chunk],x=xt[chunk],step=t[chunk])
            terms=detail_components(pred,velocity[chunk],mask[chunk],include_detail=include_detail)
            numerator=torch.stack([terms[key][0] for key in loss_keys])
            loss=(numerator/counts.to(numerator.dtype)*numerator.new_tensor(loss_weights)).sum()
            scaler.scale(loss).backward()
            totals=totals+numerator.detach().double()
        sync_gradients(model);totals=cpu_all_reduce(totals)
        old_scale=scaler.get_scale();scaler.step(optim);scaler.update()
        if scaler.get_scale()<old_scale:
            overflow+=1
            if rank==0:print(json.dumps({'phase':'scale_backoff','step':step,'scale':scaler.get_scale()}),flush=True)
            if overflow>30:raise RuntimeError('too many FP16 overflows')
            continue
        if ema is not None:
            ema.update(model)
        overflow=0;scheduler.step();step+=1
        if rank==0:
            means=(totals/counts).tolist()
            progress={'arm':'A','phase':'training','step':step,**dict(zip(loss_keys,means)),
                      'loss':sum(value*weight for value,weight in zip(means,loss_weights)),
                      'seconds':time.time()-tick,'elapsed_seconds':time.time()-starttime,
                      'lr_next':optim.param_groups[0]['lr'],'scale':scaler.get_scale(),
                      'peak_gpu_gib':torch.cuda.max_memory_allocated()/1024**3,'timestamp':time.time()}
            atomic(a.out/'progress.json',progress);print(json.dumps(progress),flush=True)
        stop=torch.tensor(int(STOP),device='cpu');dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if step%250==0 or step==a.stop or stop.item():
            checkpoint_name=save(a.out,model,optim,scaler,scheduler,step,identity,ema)
            val_manifest=a.manifest.with_name('dev.json')
            if not val_manifest.exists(): val_manifest=a.manifest.with_name('val.json')
            if val_manifest.exists():
                val_records=json.loads(val_manifest.read_text())
                evaluation_model=ema.ema_model if ema is not None else model
                prior=validation_prior_loss(
                    evaluation_model,source,loader,a.dataset,val_records,device,step,
                    local_batch,a.pairing,micro_batch,input_device,a.variant)
                if rank==0:
                    chosen=record_and_select(a.out/'validation',{'step':step,'split':'validation',
                        'prior_loss':prior,'checkpoint':checkpoint_name,'count':len(val_records),
                        'pairing':a.pairing})
                    print(json.dumps({'phase':'checkpoint','selected':chosen['checkpoint'],'prior_loss':prior}),flush=True)
        if stop.item():break
    if rank==0:atomic(a.out/'state.json',{'phase':'segment_stopped','successful_updates':step,'timestamp':time.time()})
    dist.destroy_process_group()


if __name__=='__main__':main()
