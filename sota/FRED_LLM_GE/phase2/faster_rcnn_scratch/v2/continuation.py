"""Audited migration of unchanged SGD state when extending patience 5 to 10."""
from pathlib import Path

from . import common, monitoring


def compatible(old, new, old_manifest, new_manifest):
    extension = (old.get('epoch_monitoring', {}).get('patience'), new.get('epoch_monitoring', {}).get('patience'))
    if extension not in ((5,10),(10,20)):
        raise ValueError('Unsupported patience continuation')
    if extension == (10,20) and (new.get('final_seeds') != [1] or 1 not in old.get('final_seeds', [])):
        raise ValueError('Patience-20 extension is for seed 1 only')
    def recipe(protocol):
        value = dict(protocol)
        value.pop('continuation_from', None)
        value.pop('prior_test_exposure', None)
        value.pop('resume_held_job', None)
        if extension == (10,20):
            value.pop('final_seeds', None)
        value.pop('server_port', None)  # Derived from fresh run tag; no LLM used.
        value['epoch_monitoring'] = dict(value['epoch_monitoring'], patience=extension[1])
        return value
    if recipe(old) != recipe(new):
        raise ValueError('Training or selection recipe changed beyond patience')
    for key in ('detector_versions', 'controller_versions', 'data_hashes'):
        if old_manifest[key] != new_manifest[key]:
            raise ValueError('Continuation dependencies or data changed: '+key)
    prefix = 'sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/v2/'
    allowed = {prefix+n for n in ['monitoring.py','cli.py','final_only.py','continuation.py',
                                  'test_monitoring.py','test_continuation.py']}
    a, b = old_manifest['source_hashes'], new_manifest['source_hashes']
    changed = {key for key in set(a)|set(b) if a.get(key)!=b.get(key)}
    if changed-allowed:
        raise ValueError('Protected executable source changed: '+str(sorted(changed-allowed)))


def migrate(run, source):
    import torch
    from .worker import task_identity, atomic_torch
    run, source = Path(run).resolve(), Path(source).resolve()
    with common.locked(source/'.supervisor.lock'), common.locked(run/'.supervisor.lock'):
        source_state=common.read(source/'state.json')
        source_stopped=(source/'STOP').exists() and source_state['stage']=='stopped'
        selected_tasks=[p.name for p in (run/'tasks').iterdir()]
        completed_snapshot=all(source_state.get('tasks',{}).get(n,{}).get('status')=='complete' for n in selected_tasks)
        if not source_stopped and not completed_snapshot:
            raise ValueError('Source must be stopped or selected task snapshots complete')
        old_manifest, manifest = common.verify_run(source), common.verify_run(run)
        old, new = common.read(source/'protocol.json'), common.read(run/'protocol.json')
        if new.get('continuation_from') != str(source):
            raise ValueError('Frozen protocol does not authorize this continuation source')
        compatible(old,new,old_manifest,manifest)
        if (run/'continuation.json').exists():
            raise ValueError('Migration already recorded; resume instead of migrating again')
        records = []
        for task_dir in sorted((source/'tasks').iterdir()):
            checkpoint = task_dir/'training.pt'
            if not checkpoint.exists():
                continue
            target=run/'tasks'/task_dir.name
            if not target.exists():
                continue
            old_task, new_task=common.read(task_dir/'task.json'),common.read(target/'task.json')
            if old_task != new_task:
                raise ValueError('Task or seed identity changed')
            old_identity=task_identity(source,old_task,old_manifest)
            identity=task_identity(run,new_task,manifest)
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            if saved['identity']!=old_identity:
                raise ValueError('Source training checkpoint provenance mismatch')
            if saved['initialization'] != common.read(task_dir/'resolved.json')['initialization']:
                raise ValueError('Source initialization mismatch')
            # Avoid mixing any previously created target checkpoint or test outputs.
            if any(target.glob('*.pt')) or (target/'learning_curves.json').exists():
                raise ValueError('Continuation target already contains training artifacts')
            old_sha=common.sha(checkpoint)
            saved['identity']=identity
            atomic_torch(target/'training.pt',saved)
            history_path=task_dir/'learning_curves.json'
            rows=[]
            if history_path.exists():
                history=common.read(history_path)
                if history['identity']!=old_identity:
                    raise ValueError('Source curve provenance mismatch')
                rows=history['rows']
                selected=monitoring.decision(rows,new['epoch_monitoring']['patience'])
                common.write(target/'learning_curves.json',dict(history,identity=identity,selection=selected))
                best=torch.load(task_dir/'best.pt',map_location='cpu',weights_only=False)
                if best['identity']!=old_identity or best['epoch']!=selected['best_epoch']:
                    raise ValueError('Source best checkpoint differs from curve selection')
                best['identity']=identity
                atomic_torch(target/'best.pt',best)
                monitoring.plot_history(target,rows,selected)
            # No selected model.pt, selection.json, result.json or official-test cache
            # is migrated: continued SGD must determine the new selected checkpoint.
            record={'task':task_dir.name,'source_identity':old_identity,'new_identity':identity,
                    'epoch':saved['epoch'],'next_position':saved['next_position'],
                    'steps':saved['steps'],'source_checkpoint_sha256':old_sha,
                    'new_checkpoint_sha256':common.sha(target/'training.pt'),
                    'source_history_sha256':common.sha(history_path) if rows else None,
                    'history_epochs':len(rows),'source_directory':str(task_dir)}
            if (task_dir/'resources.json').exists():
                common.write(target/'resources.json',common.read(task_dir/'resources.json'))
                record['source_resources_sha256']=common.sha(task_dir/'resources.json')
            records.append(record)
            common.write(target/'progress.json',{'epoch':saved['epoch'],'steps':saved['steps'],
                         'next_position':saved['next_position'],'stage':'continued_training'})
        common.freeze(run/'continuation.json',{'source_run':str(source),'tasks':records,
            'protocol_sha256':manifest['protocol_sha256'],
            'change':f"Patience {old['epoch_monitoring']['patience']} to {new['epoch_monitoring']['patience']}; preserved SGD, optimizer, ordering and all RNG states",
            'test_outputs_reused':False})
        return records


def release_paused_workflow(run):
    """Release only the explicitly authorized held successor; never remove STOP."""
    import subprocess
    run=Path(run).resolve()
    spec=common.read(run/'protocol.json')['resume_held_job']
    # Wait for this allocation to release its GPU before waking two source workers.
    if (run/'state.json').exists():
        from .slurm import Slurm, ACTIVE
        scheduler=Slurm(run)
        tasks=common.read(run/'state.json')['tasks']
        for task in tasks.values():
            if task.get('job') and scheduler.state(task['job']) in ACTIVE | {'UNKNOWN'}:
                return False
    source=Path(spec['source_run'])
    marker=common.read(source/'control/seed1_pat20_pause.json')
    if marker['extension_run']!=str(run) or marker['held_job']!=spec['job']:
        raise ValueError('Pause authorization does not match this extension')
    if (source/'STOP').exists() or common.read(source/'state.json')['stage'] in ('stopped','blocked'):
        common.write(run/'workflow_resumption.json',{'state':'cancelled','reason':'Source explicitly stopped or blocked; held job not released'})
        return True
    output=subprocess.check_output(['scontrol','show','job',spec['job'],'-o'],text=True)
    if 'JobState=CANCELLED' in output:
        common.write(run/'workflow_resumption.json',{'state':'cancelled','job':spec['job']})
        return True
    if 'JobState=PENDING' in output and 'Reason=JobHeldUser' in output:
        subprocess.check_call(['scontrol','release',spec['job']])
    elif 'JobState=PENDING' not in output and 'JobState=RUNNING' not in output and 'JobState=COMPLETED' not in output:
        raise ValueError('Unexpected held successor state: '+output)
    common.write(run/'workflow_resumption.json',{'state':'released','job':spec['job'],'source_run':str(source)})
    return True
