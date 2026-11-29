"""Scheme A training: Matérn noise and a beam-conditioned velocity network.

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
from model.matern_source import SourceSampler,path_triplet
from cross_array.model import SourceObservationUNO
from training.complex_grad_scaler import ComplexGradScaler
from training.detail_losses import detail_components
from training.optimization import OptimizerStepScheduler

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

def sample_matern(sampler,meta,device,namespace):
    return sampler.sample(meta,device=device,namespace=namespace)

def save(out,model,optim,scaler,scheduler,step,identity):
    rank=dist.get_rank(); hashes=[None]*dist.get_world_size()
    dist.all_gather_object(hashes,state_sha(model))
    if len(set(hashes))!=1: raise RuntimeError('model ranks diverged')
    saved=[None]
    if rank==0:
        committed=out/'committed.json'
        prev=json.loads(committed.read_text()) if committed.exists() else {'slot':1}
        slot=1-prev['slot'];path=out/f'checkpoint_{slot}.pt';temp=path.with_suffix('.pt.tmp')
        torch.save(dict(model=model.state_dict(),optim=optim.state_dict(),scaler=scaler.state_dict(),
                        scheduler=scheduler.state_dict(),step=step,identity=identity),temp)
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


def validation_prior_loss(model,sampler,loader,dataset,records,device,step,local_batch,pairing,micro_batch,input_device):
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
        z=sampler.sample(meta,device=device,namespace=f'val-{step}')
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
            value,support=detail_components(prediction,velocity[chunk],mask[chunk])['fm']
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
    p.add_argument('--variant',default='AP',choices=('AP','B'))
    p.add_argument('--pairing',default='independent',choices=('independent','ot'))
    p.add_argument('--ot-gradient-weight',type=float,default=0.0,
                   help='Weight of the valid-neighbor gradient cost in training OT')
    p.add_argument('--micro-batch',type=int,
                   help='Per-GPU forward chunk; keep the same global batch and pairing')
    p.add_argument('--cpu-inputs',action='store_true',
                   help='Interpolate and prepare inputs and targets on CPU before copying to GPU')
    a=p.parse_args()
    if not 0 <= a.ot_gradient_weight < float('inf'):
        p.error('--ot-gradient-weight must be finite and nonnegative')
    if a.ot_gradient_weight > 0 and a.pairing != 'ot':
        p.error('--ot-gradient-weight requires --pairing ot')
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
    torch.manual_seed(a.seed);model=SourceObservationUNO('T0', variant=a.variant).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1e-3,betas=(.9,.999),weight_decay=1e-5,foreach=False)
    scaler=ComplexGradScaler('cuda');scheduler=OptimizerStepScheduler(optim,total_steps=5000,warmup_steps=500)
    identity={'seed':a.seed,'manifest_sha256':sha(a.manifest),'arm':'A','variant':a.variant,'pairing':a.pairing,'global_batch':128,
              'world_size':world,'local_batch':local_batch,'backend':'gloo_cpu_reduce',
              'total_steps':5000,'plan':
              '340a447165bc3dc421efcfc78b693864c977b2b01fb301a939dce7700d25ab04',
              'train_source_sha256':sha(__file__),'dataset_source_sha256':sha(Path(__file__).with_name('dataset.py'))}
    if micro_batch!=local_batch:
        identity['micro_batch']=micro_batch
    if a.cpu_inputs:
        identity['input_device']='cpu'
    if a.ot_gradient_weight > 0:
        identity['ot_gradient_weight'] = a.ot_gradient_weight
        identity['ot_pair_sha256'] = sha(Path(__file__).with_name('ot_pair.py'))
        identity['dev_ot_cost'] = 'masked_pixel_squared_error'
    start=0;committed=a.out/'committed.json'
    if committed.exists():
        record=json.loads(committed.read_text());path=a.out/record['path']
        if sha(path)!=record['sha256']:raise RuntimeError('checkpoint checksum mismatch')
        ck=torch.load(path,map_location='cpu',weights_only=False)
        if ck['identity']!=identity:
            old=dict(identity)
            old['train_source_sha256']=sha(Path(__file__).with_name('train_a_gloo.py'))
            if ck['identity']!=old or ck['step']!=200:raise RuntimeError('unrecognized pilot identity')
            if rank==0:atomic(a.out/'migration.json',{'from':'train_a_gloo.py','step':200,
                'checkpoint_sha256':record['sha256'],'old_source_sha256':old['train_source_sha256'],
                'new_source_sha256':identity['train_source_sha256'],'reason':'enable scheduled validation'})
        model.load_state_dict(ck['model']);optim.load_state_dict(ck['optim'])
        scaler.load_state_dict(ck['scaler']);scheduler.load_state_dict(ck['scheduler']);start=ck['step']
        if state_sha(model)!=record['model_sha256']:raise RuntimeError('model resume mismatch')
        if start>=a.stop: raise ValueError('stop does not advance the committed step')
        del ck
    sampler=SourceSampler('MS',resolution=256,seed=a.seed)
    if rank==0:
        atomic(a.out/'identity.json',identity)
        atomic(a.out/'source.json',{'source':'MS','pairing':a.pairing,'specification':sampler.specification()})
        print(json.dumps({'phase':'ready','step':start,'parameters':sum(x.numel() for x in model.parameters()),
                          'world_size':world,'local_batch':local_batch,'micro_batch':micro_batch,
                          'input_device':input_device.type,'source_extent':sampler.extent}),flush=True)
    step=start;overflow=0;starttime=time.time()
    while step<a.stop:
        tick=time.time();all_indices=indices_for(manifest,a.seed,step)
        idx=all_indices[rank*local_batch:(rank+1)*local_batch]
        records=[manifest[i] for i in idx]
        queries,condition,target,mask=load_batch(loader,a.dataset,records,input_device,device)
        meta=[{'scene_id':q['scene']+'|slot'+str(rank*local_batch+j),'steering_deg':q['angle']} for j,q in enumerate(queries)]
        t=torch.rand(local_batch,generator=torch.Generator(device=device).manual_seed(seed_for(a.seed,'time',step,rank)),device=device)
        loss_keys=('fm','haar1','haar2')
        zeros=torch.zeros_like(target)
        mask_terms=detail_components(zeros,zeros,mask)
        counts=cpu_all_reduce(torch.stack([mask_terms[key][1] for key in loss_keys]).double())
        if (counts<=0).any():raise RuntimeError('empty mask support')
        optim.zero_grad(set_to_none=True)
        z=sample_matern(sampler,meta,device,'train-update-'+str(step))
        if a.pairing=='ot':
            from ot_pair import reorder_noise
            z=reorder_noise(z,target,mask,gradient_weight=a.ot_gradient_weight)
        xt,velocity=path_triplet(z,target,t)
        # Pair and normalize the original global batch before accumulating gradients.
        totals=torch.zeros(3,device=device,dtype=torch.float64)
        for start in range(0,local_batch,micro_batch):
            chunk=slice(start,start+micro_batch)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=model(image=condition[chunk],x=xt[chunk],step=t[chunk])
            terms=detail_components(pred,velocity[chunk],mask[chunk])
            numerator=torch.stack([terms[key][0] for key in loss_keys])
            loss=(numerator/counts.to(numerator.dtype)*numerator.new_tensor([1.,.05,.05])).sum()
            scaler.scale(loss).backward()
            totals=totals+numerator.detach().double()
        sync_gradients(model);totals=cpu_all_reduce(totals)
        old_scale=scaler.get_scale();scaler.step(optim);scaler.update()
        if scaler.get_scale()<old_scale:
            overflow+=1
            if rank==0:print(json.dumps({'phase':'scale_backoff','step':step,'scale':scaler.get_scale()}),flush=True)
            if overflow>30:raise RuntimeError('too many FP16 overflows')
            continue
        overflow=0;scheduler.step();step+=1
        if rank==0:
            means=(totals/counts).tolist()
            progress={'arm':'A','phase':'training','step':step,'fm':means[0],'haar1':means[1],
                      'haar2':means[2],'loss':means[0]+.05*(means[1]+means[2]),
                      'seconds':time.time()-tick,'elapsed_seconds':time.time()-starttime,
                      'lr_next':optim.param_groups[0]['lr'],'scale':scaler.get_scale(),
                      'peak_gpu_gib':torch.cuda.max_memory_allocated()/1024**3,'timestamp':time.time()}
            atomic(a.out/'progress.json',progress);print(json.dumps(progress),flush=True)
        stop=torch.tensor(int(STOP),device='cpu');dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if step%250==0 or step==a.stop or stop.item():
            checkpoint_name=save(a.out,model,optim,scaler,scheduler,step,identity)
            val_manifest=a.manifest.with_name('dev.json')
            if not val_manifest.exists(): val_manifest=a.manifest.with_name('val.json')
            if val_manifest.exists():
                val_records=json.loads(val_manifest.read_text())
                prior=validation_prior_loss(
                    model,sampler,loader,a.dataset,val_records,device,step,local_batch,a.pairing,micro_batch,input_device)
                if rank==0:
                    chosen=record_and_select(a.out/'validation',{'step':step,'split':'validation',
                        'prior_loss':prior,'checkpoint':checkpoint_name,'count':len(val_records),
                        'pairing':a.pairing})
                    print(json.dumps({'phase':'checkpoint','selected':chosen['checkpoint'],'prior_loss':prior}),flush=True)
        if stop.item():break
    if rank==0:atomic(a.out/'state.json',{'phase':'segment_stopped','successful_updates':step,'timestamp':time.time()})
    dist.destroy_process_group()


if __name__=='__main__':main()
