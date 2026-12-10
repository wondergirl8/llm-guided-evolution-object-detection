"""Fixed-budget epochs with comparable sample-weighted checkpoint loss curves."""
import hashlib
import random
from types import SimpleNamespace

import numpy as np
import torch

from . import common
from .training import train, Paused, capture_rng, restore_rng


def mean_losses(records):
    count=sum(r['samples'] for r in records)
    if not count:
        raise ValueError('Empty loss partition')
    keys=set(records[0]['sums'])
    if any(set(r['sums'])!=keys for r in records):
        raise ValueError('Loss components changed between batches')
    return {k:sum(r['sums'][k] for r in records)/count for k in sorted(keys)}


def evaluate_partition(model, protocol, task_dir, identity, epoch, label, root, members, step, width, should_stop):
    from sota.FRED_LLM_GE.phase1_detection.proxy_data import load_exported_split
    from sota.FRED_LLM_GE.phase1_detection.adapters.faster_rcnn_scratch import resized_data
    from sota.FRED_LLM_GE.phase1_detection.seeds.faster_rcnn.train_eval import prepare_batch
    export_step = protocol.get('validation_export_step', step) if label == 'validation' else step
    checkpoint=common.sha(task_dir/'training.pt')
    records=[]
    model.eval()
    for sequence,folder in members:
        path=task_dir/'loss_epochs'/f'{epoch:03d}'/label/f'{sequence}.json'
        if path.exists():
            record=common.read(path)
            if record['identity']!=identity or record['checkpoint']!=checkpoint:
                raise ValueError('Loss cache provenance mismatch')
            records.append(record)
            continue
        if should_stop():raise Paused('Continue checkpoint loss scoring by sequence')
        # Proposal sampling uses randomness even without gradients. Pin each sequence
        # independently so a restart does not change loss measurements.
        seed=int(hashlib.sha256(f'{identity}:{epoch}:{label}:{sequence}'.encode()).hexdigest()[:8],16)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        data=resized_data(load_exported_split(root, [(sequence, folder)], expected_step=export_step, frame_step=step),width)
        sums={};samples=0
        with torch.no_grad():
            for start in range(0,len(data['images']),2):
                if should_stop():raise Paused('Continue loss scoring after shutdown')
                indices=list(range(start,min(start+2,len(data['images']))))
                loss,logged=model.parse_losses(model(**prepare_batch(model,data,indices,False),mode='loss'))
                values={k:float(v.item() if hasattr(v,'item') else v) for k,v in logged.items() if 'loss' in k}
                values['loss']=float(loss.item())
                if any(not np.isfinite(v) for v in values.values()):raise ValueError('Nonfinite checkpoint loss')
                for k,v in values.items():sums[k]=sums.get(k,0.)+v*len(indices)
                samples+=len(indices)
        record={'identity':identity,'checkpoint':checkpoint,'samples':samples,'sums':sums}
        common.write(path,record);records.append(record)
        common.write(task_dir/'progress.json',{'epoch':epoch,'stage':'loss_'+label,'sequences':len(records),'expected_sequences':len(members)})
    return mean_losses(records)


def plot(task_dir,rows):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (task_dir/'loss_curves.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['epoch','training_loss','validation_loss'])
        writer.writerows([r['epoch'],r['training']['loss'],r['validation']['loss']] for r in rows)
    fig,ax=plt.subplots(figsize=(9,5))
    for label in ['training','validation']:
        ax.plot([r['epoch'] for r in rows],[r[label]['loss'] for r in rows],label=label)
    ax.set(xlabel='Completed epoch',ylabel='Mean total detection loss',title='Fixed-checkpoint training and validation loss')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    temp=task_dir/'loss_curves.tmp.png';fig.savefig(temp,dpi=160);temp.replace(task_dir/'loss_curves.png');plt.close(fig)


def train_with_losses(run,task_dir,model,data,args,saved,genes,protocol,identity,save,should_stop):
    path=task_dir/'loss_curves.json'
    history=common.read(path) if path.exists() else {'identity':identity,'rows':[]}
    if history['identity']!=identity:raise ValueError('Loss history identity mismatch')
    rows=history['rows'];state=saved
    offset=common.read(task_dir/'loss_history_origin.json')['completed_epochs_without_loss'] if (task_dir/'loss_history_origin.json').exists() else 0
    if [r['epoch'] for r in rows] != list(range(offset+1, offset+len(rows)+1)):
        raise ValueError('Nonconsecutive measured loss history')
    if rows and (state is None or state['epoch']<offset+len(rows)):raise ValueError('Loss history missing its training checkpoint')
    if state is not None:model.load_state_dict(state['state_dict'],strict=True)
    while True:
        completed=state['epoch'] if state is not None else 0
        if completed>offset+len(rows):
            if completed!=offset+len(rows)+1 or state['order'] is not None:raise ValueError('Loss history/checkpoint mismatch')
            rng=capture_rng()
            buffers={k:v.detach().clone() for k,v in model.named_buffers()}
            try:
                scores={}
                for label,root,members,step in [
                    ('training',protocol['final_train_root'],protocol['final_train'],5),
                    ('validation',protocol['validation_root'],protocol['validation'],10)]:
                    scores[label]=evaluate_partition(model,protocol,task_dir,identity,completed,label,root,members,step,genes['img_width'],should_stop)
                if protocol.get('record_epoch_map'):
                    from .monitoring import epoch_scores
                    ap = epoch_scores(run,task_dir,model,genes,protocol,identity,state['initialization'],completed,state,should_stop)
                    for label in scores:
                        scores[label].update(ap[label])
                for k,v in model.named_buffers():
                    if not torch.equal(v,buffers[k]):raise ValueError('Loss evaluation changed model buffer: '+k)
            finally:
                restore_rng(rng);model.train()
            rows.append({'epoch':completed,**scores})
            common.write(path,{'identity':identity,'definition':'Sample-weighted batch losses in eval mode at the same fixed checkpoint; proposal sampling deterministic; not online SGD loss','rows':rows})
            plot(task_dir,rows)
            if protocol.get('record_epoch_map'):
                plot_maps(task_dir,rows)
        if completed>=args.epochs:
            return {'training_seconds':state['training_seconds'],'completed_epochs':completed}
        if should_stop():raise Paused('Continue fixed-budget epoch training')
        train(model,data,SimpleNamespace(**dict(vars(args),epochs=completed+1)),resume_state=state,
              progress_callback=save,should_stop=should_stop)
        state=torch.load(task_dir/'training.pt',map_location='cpu',weights_only=False)


def plot_maps(task_dir,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    measured_rows=rows
    historical=task_dir/'historical_map_rows.json'
    if historical.exists():
        old=common.read(historical)['rows']
        rows=old+[r for r in rows if r['epoch']>old[-1]['epoch']]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,['mAP50','mAP50_95']):
        for label in ['training','validation']:
            ax.plot([r['epoch'] for r in rows],[100*r[label][metric] for r in rows],label=label)
        ax.set(xlabel='Completed epoch',ylabel=metric+' (%)')
        ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Fixed epoch budget; no early stopping or best-epoch selection')
    fig.tight_layout();temp=task_dir/'learning_curves.tmp.png';fig.savefig(temp,dpi=160)
    temp.replace(task_dir/'learning_curves.png');plt.close(fig)
    common.write(task_dir/'learning_curves.json',{'rows':rows,'selection_policy':'fixed_final_epoch'})
