"""Separately authorized final retraining after an explicitly stopped search."""
import csv
import json
from pathlib import Path
import pickle
import statistics

from . import common, genome


def verify_reused_exports(exports, source_run):
    """Reuse pinned export verification; workers still stat every image before SGD."""
    expected = common.read(Path(source_run).resolve() / 'manifest.json')['data_hashes']
    for root, members, step in exports:
        size = None
        for sequence, folder in members:
            path = Path(root) / 'done' / f'{sequence}.json'
            if expected.get(str(path)) != common.sha(path):
                raise ValueError('Export differs from previously verified source: ' + str(path))
            marker = common.read(path)
            if (str(marker.get('sequence')) != str(sequence) or marker.get('hf_folder') != folder
                    or marker.get('frame_step') != step
                    or marker.get('frames', 0) <= 0
                    or marker['frames'] != len(marker.get('records', []))):
                raise ValueError('Final export marker identity mismatch')
            size = size or marker['size']
            if marker['size'] != size:
                raise ValueError('Final export dimensions differ')


def published_selection(archive, model_id, cutoff):
    manifest = archive / 'manifest.json'
    if model_id not in ('g05_slot0_p01', 'g05_slot4_p01') or cutoff != 8:
        raise ValueError('Published fixed-50 selection is limited to P4 and P6 at cutoff 8')
    matches = [row for row in common.read(manifest) if row['gene_id'] == model_id]
    if len(matches) != 1 or not 0 <= int(matches[0]['generation']) <= cutoff:
        raise ValueError('Model is absent from the published generation cutoff')
    row = matches[0]
    source = archive / f'{model_id}.py'
    text = source.read_text()
    genes = genome.parse(text)
    sha = common.sha(source)
    if sha != row['source_sha256'] or genes['img_width'] != 1280 or text != genome.render(genes):
        raise ValueError('Published architecture source differs from the frozen selection')
    result_path = archive.parents[2] / 'selected_model' / model_id / 'result.json'
    result = common.read(result_path)
    fitness = [float(row['mAP50']), float(row['mAP50_95']), int(row['params'])]
    if result['status'] != 'complete' or result['fitness'] != fitness:
        raise ValueError('Published search result differs from the generation cutoff manifest')
    return {
        'search_id': model_id, 'genes': genes, 'source_sha256': sha,
        'candidate_hash': result['candidate_hash'], 'stock_control': False,
        'validation_fitness': fitness,
        'published_cutoff_manifest_sha256': common.sha(manifest),
        'source_task': row['runtime_directory'],
    }, [source, manifest, result_path]


def configure(protocol, source_run, model_id, epochs, cutoff, validation_patience=None, continuation_from=None, only_seed=None, resume_held_job=None, final_seeds=None, training_subset=None, epoch_losses=False, task1_sources=None, published_archive=None):
    if type(epochs) is not int or epochs < 1:
        raise ValueError('Final epochs must be a positive integer')
    if protocol['train_frame_step'] != 5:
        raise ValueError('Final-only preparation requires the verified step-5 training export')
    if published_archive is not None:
        if (source_run is not None or epochs != 50 or training_subset != '152' or not epoch_losses
                or any(value is not None for value in (validation_patience, continuation_from,
                    only_seed, resume_held_job, task1_sources))):
            raise ValueError('Published selection requires fresh fixed-50 training with epoch losses')
        selected, source_paths = published_selection(published_archive, model_id, cutoff)
    else:
        source_run = Path(source_run).resolve()
        state = common.read(source_run / 'state.json')
        if state['stage'] != 'stopped' or not (source_run / 'STOP').exists():
            raise ValueError('Final-only evaluation requires a stopped source search')
        checkpoint = source_run / 'checkpoints' / f'global_gen_{cutoff}.pkl'
        archive = pickle.loads(checkpoint.read_bytes())['GLOBAL_DATA']
        if model_id not in archive:
            raise ValueError('Selected model was not scored by the approved generation cutoff')
        task = state['tasks'][model_id]
        result_path = source_run / 'tasks' / model_id / 'result.json'
        result = common.read(result_path)
        if task['status'] != 'complete' or result.get('status') != 'complete' or list(archive[model_id]['fitness']) != result['fitness']:
            raise ValueError('Selected validation fitness differs from successful cutoff archive')
        source = source_run / 'tasks' / model_id / 'source.py'
        genes = genome.parse(source.read_text())
        if genes != task['spec']['genes'] or genes['img_width'] != 1280:
            raise ValueError('Selected model source or resolution differs')
        original = common.read(source_run / 'protocol.json')
        if (list(map(tuple, protocol['final_train'])) != list(map(tuple, original['final_train']))
                or list(map(tuple, protocol['test'])) != list(map(tuple, original['test']))):
            raise ValueError('Official final train/test membership changed')
        selected = {'search_id': model_id, 'genes': genes,
                    'candidate_hash': result['candidate_hash'], 'source_sha256': common.sha(source),
                    'validation_fitness': result['fitness'], 'stock_control': False,
                    'source_run': str(source_run), 'source_checkpoint': str(checkpoint),
                    'source_checkpoint_sha256': common.sha(checkpoint),
                    'source_manifest_identity': common.json_sha(source_run / 'manifest.json')}
        source_paths = [source, checkpoint]
    protocol = dict(protocol, experiment='final_only', widths=[1280],
                    selection_generation=cutoff, final_epochs=epochs,
                    final_seeds=list(range(1, 31)), selected_architecture=selected,
                    expected_params=int(selected['validation_fitness'][2]),
                    final_train_root=protocol['train_root'], final_train_frame_step=5,
                    scheduler_excluded_nodes=['atl1-1-03-014-16-0'],
                    approval_required_after_initial=False,
                    final_initialization='Fresh deterministic random weights for each seed; no search checkpoint loading',
                    statistics={'primary_metric': 'mAP50_95',
                                'comparison': 'Descriptive single-model seed distribution; no stock comparison yet'})
    if validation_patience is not None:
        if validation_patience not in (5, 10, 20):
            raise ValueError('Unsupported patience window')
        protocol.update(final_train=protocol['train'],
            epoch_monitoring={'metric': 'validation_mAP50_95', 'patience': validation_patience,
                              'training_scores': 'full_training_partition', 'min_delta': 0.0})
        from .monitoring import validate_protocol
        validate_protocol(protocol)
    if continuation_from is not None:
        if validation_patience not in (10, 20):
            raise ValueError('Continuation requires patience 10 or 20')
        protocol['continuation_from'] = str(Path(continuation_from).resolve())
        protocol['prior_test_exposure'] += '; Prior patience-5 seed-1 epoch-7 partial official testing occurred; excluded from patience decisions.'
    if only_seed is not None:
        if only_seed != 1 or validation_patience != 20 or continuation_from is None:
            raise ValueError('Single-seed continuation requires seed 1 and patience 20')
        protocol['final_seeds'] = [1]
        protocol['prior_test_exposure'] += '; Seed-1 epoch-15 official-test report from patience-10 run already exists; extension selected by validation only.'
    if resume_held_job is not None:
        if only_seed != 1:
            raise ValueError('Held workflow resumption requires the single-seed extension')
        protocol['resume_held_job'] = {'job': str(resume_held_job), 'source_run': str(Path(continuation_from).resolve())}
    if final_seeds is not None:
        if continuation_from is not None or only_seed is not None:
            raise ValueError('Explicit seed batches require fresh training')
        if not final_seeds or any(type(s) is not int or s < 0 for s in final_seeds) or len(set(final_seeds)) != len(final_seeds):
            raise ValueError('Seeds must be distinct nonnegative integers')
        protocol['final_seeds'] = list(final_seeds)
    if training_subset is not None:
        if training_subset != '152' or validation_patience is not None or continuation_from is not None:
            raise ValueError('Explicit 152-subset profile requires fixed-budget fresh training')
        protocol['final_train'] = protocol['train']
        protocol['fixed_epoch_training_subset'] = '152_train_20_held_out'
        protocol['prior_test_exposure'] += '; Earlier g05 pilot official-test reports exist; fixed-budget batch has no test-driven per-seed epoch selection.'
    if epoch_losses:
        if validation_patience is not None or continuation_from is not None or training_subset != '152':
            raise ValueError('Loss curves require fresh fixed-budget 152-sequence training')
        protocol['epoch_losses'] = True
        protocol['record_epoch_map'] = True
        protocol['checkpoint_selection'] = 'Final epoch only; early stopping disabled'
    if task1_sources is not None:
        if final_seeds != [1,3] or epochs != 100 or not epoch_losses:
            raise ValueError('Task 1 requires seeds 1/3, loss logging and the approved budgets')
        protocol['task1_sources']={str(k):str(Path(v).resolve()) for k,v in task1_sources.items()}
        protocol['seed_epoch_budgets']={'1':100,'3':50}
        protocol['final_initialization']='Audited continuation from each seed latest SGD state; preserve optimizer/order/RNG'
    return protocol, source_paths


def initialize(run):
    from . import workflow
    protocol = common.read(run / 'protocol.json')
    selected = protocol['selected_architecture']
    common.freeze(run / 'authorization.json', {
        'type': 'final_only_after_search_cutoff',
        'protocol_sha256': common.json_sha(run / 'protocol.json'),
        'selection_generation': protocol['selection_generation'],
        'final_epochs': protocol['final_epochs'], 'final_seeds': protocol['final_seeds'],
        'models': [selected['search_id']],
        'basis': f'User selected {selected["search_id"]} with {protocol["final_epochs"]} epochs after cutoff {protocol["selection_generation"]}'})
    common.freeze(run / 'finalists.json', {
        'generation': protocol['selection_generation'],
        'protocol_sha256': common.json_sha(run / 'protocol.json'),
        'selection_policy': 'User-selected architecture frozen before official testing',
        'finalists': [selected], 'seeds': protocol['final_seeds']})
    state = dict(stage='smoke', generation=protocol['selection_generation'],
                 approved=True, tasks={}, seen={}, population=[], final_tasks=[])
    workflow.add_task(run, state, 'smoke', 'smoke')
    common.write(run / 'state.json', state)
    common.write(run / 'status.json', {'stage': 'smoke', 'generation': state['generation'],
                                      'completed_tasks': 0, 'total_tasks': 1, 'reason': None})


def summarize(run, state):
    from scipy.stats import t
    protocol = common.read(run / 'protocol.json')
    rows = []
    for name in state['final_tasks']:
        record = state['tasks'][name]
        if record['status'] != 'complete':
            raise ValueError('Every scheduled final seed must finish before publishing summary')
        result = record['result']
        rows.append(dict(task=name, seed=record['spec']['seed'],
                         test_mAP50=result['fitness'][0], test_mAP50_95=result['fitness'][1],
                         parameters=result['fitness'][2], checkpoint_sha256=result['checkpoint_sha256'],
                         report=result['report'], selected_epoch=result.get('selected_epoch', protocol['final_epochs']),
                         trained_epochs=result.get('trained_epochs', protocol['final_epochs'])))
    metrics = {}
    for key in ('test_mAP50', 'test_mAP50_95'):
        values = [100 * row[key] for row in rows]
        mean = statistics.mean(values)
        sd = statistics.stdev(values) if len(values)>1 else None
        margin = float(t.ppf(.975, len(values)-1)) * sd / len(values)**.5 if sd is not None else None
        metrics[key] = dict(mean_pp=mean, sample_sd_pp=sd,
                            mean_ci95_pp=[mean-margin, mean+margin] if margin is not None else None, values_pp=values)
    heterogeneous = len(set(protocol.get('seed_epoch_budgets', {}).values())) > 1
    if heterogeneous:
        metrics = {}  # Different training budgets are not one seed distribution.
    common.write(run / 'reports/final_seed_statistics.json', {
        'model': protocol['selected_architecture']['search_id'],
        'final_epochs': protocol['final_epochs'], 'seeds': protocol['final_seeds'],
        'metrics': metrics, 'samples': rows,
        'seed_epoch_budgets': protocol.get('seed_epoch_budgets'),
        'comparison': ('Different epoch budgets; per-seed results only, no pooled statistics' if heterogeneous else
                       'Single architecture only; no significance claim against stock or paper')})
    with (run / 'reports/final_seed_samples.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def advance(run, state, scheduler):
    from . import workflow
    workflow.reconcile(run, state, scheduler)
    if common.read(run / 'protocol.json').get('epoch_monitoring'):
        from .monitoring import aggregate
        aggregate(run)
    if state['stage'] in workflow.TERMINAL:
        return
    if state['stage'] == 'smoke':
        if not workflow.check_required(state, ['smoke']):
            if state['stage'] not in workflow.TERMINAL:
                workflow.launch_pending(run, state, scheduler)
            return
        protocol = common.read(run / 'protocol.json')
        selected = protocol['selected_architecture']
        for seed in protocol['final_seeds']:
            name = f'final_000_s{seed:02d}'
            workflow.add_task(run, state, name, 'final', selected['genes'], seed=seed)
            state['final_tasks'].append(name)
        state['stage'] = 'final_training'
    if state['stage'] != 'final_training':
        raise ValueError('Final-only run cannot perform evolution')
    if workflow.check_required(state, state['final_tasks']):
        summarize(run, state)
        if common.read(run / 'protocol.json').get('resume_held_job'):
            from .continuation import release_paused_workflow
            if not release_paused_workflow(run):
                return
        state['stage'] = 'complete'
    if state['stage'] not in workflow.TERMINAL:
        workflow.launch_pending(run, state, scheduler)
