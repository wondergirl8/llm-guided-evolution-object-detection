"""User-authorized Task 1 continuation, without silently relaxing checkpoints."""
from pathlib import Path
import torch
from . import common
from .worker import task_identity,atomic_torch


def validate_recipe(old,new,seed):
    for key in ['optimizer','backbone','events','evaluation','widths','final_train_root',
                'final_train_frame_step','validation_root','validation_frame_step','dataset_revision',
                'test_frame_step','selected_architecture','expected_params']:
        if old[key]!=new[key]:raise ValueError('Continuation changed protected recipe: '+key)
    for key in ['final_train','validation','test']:
        if list(map(tuple,old[key]))!=list(map(tuple,new[key])):raise ValueError('Split changed: '+key)
    if seed not in old['final_seeds'] or new['seed_epoch_budgets']!={'1':100,'3':50}:
        raise ValueError('Seed/budget authorization mismatch')


def migrate(run):
    run=Path(run).resolve();protocol=common.read(run/'protocol.json');manifest=common.verify_run(run)
    if (run/'task1_migration.json').exists():raise ValueError('Already migrated; resume this run')
    records=[]
    for seed,source_path in protocol['task1_sources'].items():
        source=Path(source_path);source_run=source.parents[1]
        with common.locked(source/'.worker.lock'):
            old_manifest=common.verify_run(source_run);old=common.read(source_run/'protocol.json')
            validate_recipe(old,protocol,int(seed))
            if old_manifest['detector_versions']!=manifest['detector_versions']:raise ValueError('Detector dependencies changed')
            # Build, preprocessing, genes and actual SGD math must remain identical.
            for name,sha in old_manifest['source_hashes'].items():
                if name.startswith('sota/FRED_LLM_GE/phase1_detection/') or name.endswith('/training.py') or name.endswith('/genome.py'):
                    if manifest['source_hashes'].get(name)!=sha:raise ValueError('Protected training source changed: '+name)
            target=run/'tasks'/source.name
            if any(target.glob('*.pt')):raise ValueError('Target is not fresh')
            old_task=common.read(source/'task.json');new_task=common.read(target/'task.json')
            if old_task!=new_task:raise ValueError('Architecture/seed task changed')
            old_id=task_identity(source_run,old_task,old_manifest);new_id=task_identity(run,new_task,manifest)
            state=torch.load(source/'training.pt',map_location='cpu',weights_only=False)
            if state['identity']!=old_id:raise ValueError('Source identity mismatch')
            if state['epoch']>protocol['seed_epoch_budgets'][seed]:raise ValueError('Checkpoint beyond budget')
            before=common.sha(source/'training.pt');state['identity']=new_id
            atomic_torch(target/'training.pt',state)
            losses=source/'loss_curves.json'
            if losses.exists():
                history=common.read(losses)
                if history['identity']!=old_id:raise ValueError('Loss history identity mismatch')
                common.write(target/'loss_curves.json',dict(history,identity=new_id))
            else:
                common.write(target/'loss_history_origin.json',{'completed_epochs_without_loss':state['epoch'],
                    'note':'Historical loss unavailable; first new measurement follows another SGD epoch'})
                maps=common.read(source/'learning_curves.json')
                common.write(target/'historical_map_rows.json',{'rows':maps['rows'],'source_identity':old_id,'source_history_sha256':common.sha(source/'learning_curves.json')})
            if (source/'resources.json').exists():common.write(target/'resources.json',common.read(source/'resources.json'))
            common.write(target/'progress.json',{'epoch':state['epoch'],'next_position':state['next_position'],'steps':state['steps'],'stage':'continued_training'})
            records.append({'seed':int(seed),'source':str(source),'source_identity':old_id,'new_identity':new_id,
                'source_checkpoint_sha256':before,'new_checkpoint_sha256':common.sha(target/'training.pt'),
                'epoch':state['epoch'],'next_position':state['next_position'],'budget':protocol['seed_epoch_budgets'][seed]})
    common.freeze(run/'task1_migration.json',{'records':records,'no_test_or_selected_checkpoint_reuse':True})
    return records
