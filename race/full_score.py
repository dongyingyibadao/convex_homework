"""Recompute full official FineWeb CE from a frozen checkpoint; supports one GPU or torchrun."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from .audit import DATA, TARGETS, VALID, VALID_DIGEST, token_count, token_losses
from .course_bundle import digest
from .common import write_json


@torch.inference_mode()
def score_batch(model, shard, first_input, rows, length, device):
    end = first_input + rows*length + 1
    ids = torch.from_numpy(np.asarray(shard[first_input:end],dtype=np.int64)).to(device)
    x, y = ids[:-1].view(rows,length), ids[1:].view(rows,length)
    with torch.autocast(device.type,dtype=torch.bfloat16):
        logits = model(x)
    flat = logits.flatten(0,1)
    target = y.reshape(-1)
    # Chunk the score conversion to bound memory and accumulate in FP64.
    nll = torch.zeros((),dtype=torch.float64,device=device)
    for i in range(0,target.numel(),2048):
        losses = token_losses(model, flat[i:i+2048], target[i:i+2048])
        nll += losses.sum(dtype=torch.float64)
    return nll, y.numel()


def evaluate(args):
    rank,world,local = (int(os.getenv(key,default)) for key,default in
                        [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    device = torch.device('cuda',local)
    torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group('nccl',device_id=device)
    candidates = [args.run.resolve(), *(p.resolve() for p in args.compare_run)]
    if rank == 0:
        metrics = []
        for candidate in candidates:
            reports = candidate/'evaluations.jsonl'
            if reports.is_file() and (candidate/'model/model.pt').is_file():
                last = json.loads(reports.read_text().splitlines()[-1])
                if last.get('scope') == 'validation' and last.get('targets') == TARGETS:
                    metrics.append((last['loss'], str(candidate)))
        if not metrics:
            raise ValueError('No complete scored checkpoint to verify')
        selected = min(metrics)[1]
    else:
        selected = None
    choice = [selected]
    if world>1:
        dist.broadcast_object_list(choice,src=0)
    run = Path(choice[0])
    checkpoint = run/'model/model.pt'
    data = args.data_dir/VALID
    if rank==0:
        file_sha = digest(data)
        if file_sha != VALID_DIGEST:
            raise ValueError(f'Validation fingerprint mismatch: {file_sha}')
        checkpoint_sha = digest(checkpoint)
    if token_count(data)!=TARGETS+1:
        raise ValueError('Unexpected validation target count')
    shard = np.memmap(data,'<u2',mode='r',offset=1024)
    meta = json.loads((run/'manifest.json').read_text())
    context = meta['arguments'].get('eval_seq_len', meta['config']['block_size'])
    sys.path.insert(0,str(run))
    from infer import load_model
    model = load_model(run/'model',device).eval()
    count = sum(p.numel() for p in model.parameters())
    if count!=meta['model_parameters'] or context>model.config.block_size:
        raise ValueError('Loaded model parameters or evaluation context mismatch')
    windows,tail = divmod(TARGETS,context)
    start,stop = windows*rank//world, windows*(rank+1)//world
    nll = torch.zeros((),dtype=torch.float64,device=device)
    n = 0
    if world>1:dist.barrier()
    torch.cuda.synchronize(device)
    begun = time.perf_counter()
    for window in range(start,stop,args.batch_size):
        rows = min(args.batch_size,stop-window)
        value,targets = score_batch(model,shard,window*context,rows,context,device)
        nll += value
        n += targets
    if rank==world-1 and tail:
        value,targets = score_batch(model,shard,windows*context,1,tail,device)
        nll += value
        n += targets
    stats = torch.stack((nll,torch.tensor(n,dtype=torch.float64,device=device)))
    local_summary = {'rank':rank,'windows':[start,stop],'tail_targets':tail if rank==world-1 else 0,
                     'targets':n,'gpu':torch.cuda.get_device_name(device)}
    ranks=[None]*world
    if world>1:
        dist.all_reduce(stats)
        dist.all_gather_object(ranks,local_summary)
    else:ranks=[local_summary]
    summed,total = stats.tolist()
    seconds=time.perf_counter()-begun
    if total != TARGETS or not math.isfinite(summed):
        raise ValueError(f'Invalid corpus totals {summed} {total}')
    if rank==0:
        loss=summed/total
        val_reports=[json.loads(s) for s in (run/'evaluations.jsonl').read_text().splitlines()]
        logged=val_reports[-1]['loss']
        precision = ('BF16 autocast, exact target log probability, FP64 sum'
                     if getattr(model, 'adaptive_head', None) is not None
                     else 'BF16 autocast, FP32 full-vocab CE, FP64 sum')
        report={'scope':'full','run':run.name,'date_utc':datetime.now(timezone.utc).isoformat(),
                'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_sha,
                'validation_sha256':file_sha,'model_parameters':count,'context_tokens':context,
                'validation_tokens':len(shard),'targets':int(total),'windows':windows,'tail_targets':tail,
                'rank_coverage':ranks,'precision':precision,
                'nll_sum':summed,'nll_nats_per_target':loss,'logged_loss':logged,
                'delta_from_logged':loss-logged,'rescore_wall_seconds':seconds,'batch_size_per_rank':args.batch_size,
                'torch':torch.__version__,'qualifies':loss<=3.28}
        write_json(args.output,report)
        print(json.dumps(report,indent=2),flush=True)
    if world>1:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--compare-run',action='append',type=Path,default=[],
                   help='Choose completed checkpoint with lowest logged full loss before independent rescore')
    p.add_argument('--data-dir',type=Path,default=DATA)
    p.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args()
    if a.batch_size<=0:p.error('batch size must be positive')
    evaluate(a)
