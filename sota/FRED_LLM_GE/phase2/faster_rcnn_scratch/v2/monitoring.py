"""Validation-only epoch selection with durable, sequence-resumable learning curves."""
import math

from . import common
from .training import Paused, capture_rng, restore_rng


def decision(rows, patience):
    """Strict improvements; ties count toward patience. Earliest peak wins."""
    if not rows:
        return {'best_epoch': None, 'bad_epochs': 0, 'stop': False}
    best, bad = rows[0], 0
    for row in rows:
        score = row['validation']['mAP50_95']
        if not math.isfinite(score):
            raise ValueError('Nonfinite validation fitness')
        if score > best['validation']['mAP50_95']:
            best, bad = row, 0
        elif row['epoch'] != best['epoch']:
            bad += 1
    return {'best_epoch': best['epoch'], 'bad_epochs': bad, 'stop': bad >= patience}


def validate_protocol(protocol):
    config = protocol['epoch_monitoring']
    train = {str(s) for s, _ in protocol['final_train']}
    val = {str(s) for s, _ in protocol['validation']}
    test = {str(s) for s, _ in protocol['test']}
    if (len(train) != 152 or len(val) != 20 or len(test) != 59
            or train & val or (train | val) & test):
        raise ValueError('Epoch monitoring requires disjoint 152/20/59 membership')
    patience = config.get('patience')
    if type(patience) is not int or patience not in (5, 10, 20):
        raise ValueError('Unsupported patience window')
    if config != {'metric': 'validation_mAP50_95', 'patience': patience,
                  'training_scores': 'full_training_partition', 'min_delta': 0.0}:
        raise ValueError('Unexpected frozen epoch-monitoring policy')


def run_epochs(model, args, *, resume_state, load_state, train_epoch, score_epoch,
               save_best, load_best, read_history, write_history, should_stop, patience=5):
    """Complete/recover each epoch's scores before permitting another training epoch."""
    history = read_history()
    state = resume_state
    if [r['epoch'] for r in history] != list(range(1, len(history)+1)):
        raise ValueError('Nonconsecutive learning-curve history')
    if history and (state is None or state['epoch'] < len(history)):
        raise ValueError('Missing or stale checkpoint for learning-curve history')
    if state is not None:
        load_state(state)
    while True:
        completed = state['epoch'] if state is not None else 0
        if completed > len(history):
            if completed != len(history) + 1 or state['order'] is not None:
                raise ValueError('Monitoring history/checkpoint epoch mismatch')
            if should_stop():
                raise Paused('Continue epoch monitoring after allocation')
            rng = capture_rng()
            try:
                scores = score_epoch(completed, state)
            finally:
                restore_rng(rng)
                model.train()
            row = dict(epoch=completed, **scores)
            prospective = history + [row]
            selected = decision(prospective, patience)
            # Best is durable before the history commit; a crash just repeats scoring.
            if selected['best_epoch'] == completed:
                save_best(state, row)
            history = prospective
            write_history(history, selected)
        selected = decision(history, patience)
        if selected['stop'] or completed >= args.epochs:
            load_best(selected['best_epoch'])
            return {'completed_epochs': completed, 'selected_epoch': selected['best_epoch'],
                    'training_seconds': state['training_seconds'],
                    'stopped_early': selected['stop']}
        if should_stop():
            raise Paused('Continue next training epoch after allocation')
        target = completed + 1
        train_epoch(target, state)
        state = load_state(None)


def epoch_scores(run, task_dir, model, genes, protocol, identity, initialization,
                 epoch, state, should_stop):
    import torch
    from .worker import adapter_for, resources
    from sota.FRED_LLM_GE.phase1_detection.proxy_data import load_exported_split, REVISION
    from sota.FRED_LLM_GE.phase1_detection.candidate_runner import predict_frames
    from sota.FRED_LLM_GE.phase1_detection import map_reporter
    directory = task_dir / 'epochs' / f'{epoch:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / 'checkpoint.json'
    # Identity is pinned to the durable epoch checkpoint, never to a later epoch.
    if not checkpoint.exists():
        common.write(checkpoint, {'sha256': common.sha(task_dir / 'training.pt'),
                                  'epoch': epoch, 'identity': identity})
    pinned = common.read(checkpoint)
    if pinned != {'sha256': common.sha(task_dir / 'training.pt'),
                  'epoch': epoch, 'identity': identity}:
        raise ValueError('Epoch checkpoint identity changed during scoring')
    adapter = adapter_for(model, genes, protocol['optimizer'], initialization)
    settings = dict(protocol['evaluation'], batch_size=2, img_width=genes['img_width'])
    scores = {}
    model.eval()
    for label, root, members, step in [
        ('training', protocol['final_train_root'], protocol['final_train'], 5),
        ('validation', protocol['validation_root'], protocol['validation'], 10)]:
        metric_path = directory / f'{label}.json'
        if metric_path.exists():
            record = common.read(metric_path)
            if record['identity'] != identity or record['checkpoint_sha256'] != pinned['sha256']:
                raise ValueError('Epoch metric provenance mismatch')
            scores[label] = record['metrics']
            continue
        frames, expected = [], []
        for number, (sequence, folder) in enumerate(members, 1):
            if should_stop():
                raise Paused('Continue epoch scoring by sequence')
            def predict():
                export_step = protocol.get('validation_export_step', step) if label == 'validation' else step
                data = load_exported_split(root, [(sequence, folder)], expected_step=export_step,
                                           frame_step=step)
                with torch.no_grad():
                    return predict_frames(adapter, model, data, settings, 'cuda'), data['sample_ids']
            chunk = common.cached_predictions(directory / label / f'{sequence}.json',
                        identity, pinned['sha256'], predict, f'{folder}/{sequence}:')
            frames.extend(chunk['frames'])
            expected.extend(chunk['expected'])
            common.write(task_dir / 'progress.json', {'epoch': epoch, 'stage': 'epoch_' + label,
                         'sequences': number, 'expected_sequences': len(members)})
            resources(task_dir)
        metadata = dict(dataset_revision=REVISION, manifest_identity=identity,
            split_identity=f'official_challenging_monitor_{label}',
            annotation_policy='fred_coordinates_txt_clipped_to_image',
            model_identity=common.sha(task_dir / 'source.py'), checkpoint_identity=pinned['sha256'],
            code_revision=common.read(run / 'manifest.json')['git_commit'],
            postprocessing=adapter.postprocessing(settings), training_config_identity=identity,
            modality='event', benchmark_split='challenging', project_split='validation',
            official_split='challenging_train', learning_curve_partition=label, epoch=epoch)
        result, report = map_reporter.report(dict(metadata=metadata, frames=frames,
            expected_sample_ids=expected, params=sum(p.numel() for p in model.parameters())),
            sota_root=directory, gene_id=label, mode='validation')
        scores[label] = {'mAP50': result.map50, 'mAP50_95': result.map50_95}
        common.write(metric_path, {'identity': identity, 'checkpoint_sha256': pinned['sha256'],
                                   'metrics': scores[label], 'report': str(report)})
    return scores


def plot_history(task_dir, rows, selected):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (task_dir / 'learning_curves.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'training_mAP50', 'validation_mAP50',
                         'training_mAP50_95', 'validation_mAP50_95'])
        for r in rows:
            writer.writerow([r['epoch'], r['training']['mAP50'], r['validation']['mAP50'],
                             r['training']['mAP50_95'], r['validation']['mAP50_95']])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ['mAP50', 'mAP50_95']):
        for label in ['training', 'validation']:
            ax.plot([r['epoch'] for r in rows], [100*r[label][metric] for r in rows], label=label)
        ax.axvline(selected['best_epoch'], ls='--', color='gray', label='Selected epoch (validation AP50:95)')
        ax.set(xlabel='Completed epoch', ylabel=metric + ' (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.tight_layout()
    temp = task_dir / 'learning_curves.tmp.png'
    fig.savefig(temp, dpi=160)
    temp.replace(task_dir / 'learning_curves.png')
    plt.close(fig)


def train_monitored(run, task_dir, model, data, args, saved, genes, protocol,
                    identity, initialization, save, should_stop):
    import torch
    from types import SimpleNamespace
    from .training import train
    from .worker import atomic_torch
    validate_protocol(protocol)
    history_path = task_dir / 'learning_curves.json'
    if history_path.exists() and common.read(history_path)['identity'] != identity:
        raise ValueError('Learning-curve provenance mismatch')
    def load(state):
        if state is not None:
            model.load_state_dict(state['state_dict'], strict=True)
            return state
        return torch.load(task_dir / 'training.pt', map_location='cpu', weights_only=False)
    def train_epoch(target, state):
        epoch_args = SimpleNamespace(**dict(vars(args), epochs=target))
        train(model, data, epoch_args, resume_state=state,
              progress_callback=save, should_stop=should_stop)
    def save_best(state, row):
        atomic_torch(task_dir / 'best.pt', {'state_dict': model.state_dict(),
                     'identity': identity, 'epoch': row['epoch'], 'validation': row['validation']})
    def load_best(epoch):
        best = torch.load(task_dir / 'best.pt', map_location='cpu', weights_only=False)
        if best['identity'] != identity or best['epoch'] != epoch:
            raise ValueError('Best checkpoint differs from validation selection')
        model.load_state_dict(best['state_dict'], strict=True)
    def write(rows, selected):
        common.write(history_path, {'identity': identity, 'rows': rows, 'selection': selected})
        plot_history(task_dir, rows, selected)
    stats = run_epochs(model, args, resume_state=saved, load_state=load,
        train_epoch=train_epoch,
        score_epoch=lambda epoch, state: dict(epoch_scores(run, task_dir, model, genes,
            protocol, identity, initialization, epoch, state, should_stop),
            last_batch_loss=state.get('last_loss')),
        save_best=save_best, load_best=load_best,
        read_history=lambda: common.read(history_path)['rows'] if history_path.exists() else [],
        write_history=write, should_stop=should_stop, patience=protocol['epoch_monitoring']['patience'])
    common.write(task_dir / 'selection.json', dict(stats, identity=identity,
                 selected_by='validation_mAP50_95', patience=protocol['epoch_monitoring']['patience']))
    return stats


def aggregate(run):
    """Online seed distributions; no official-test feedback to epoch selection."""
    import statistics
    from . import genome
    records, fingerprints = {}, {}
    for path in sorted((run / 'tasks').glob('*/learning_curves.json')):
        fingerprints[path.parent.name] = common.json_sha(path)
        records[path.parent.name] = common.read(path)
    if not records:
        return
    target = run / 'reports/learning_curve_statistics.json'
    identity = genome.digest(fingerprints)
    if target.exists() and common.read(target)['identity'] == identity:
        return
    epochs = sorted({r['epoch'] for record in records.values() for r in record['rows']})
    summary = []
    for epoch in epochs:
        rows = [r for record in records.values() for r in record['rows'] if r['epoch'] == epoch]
        point = {'epoch': epoch, 'n_seeds': len(rows)}
        for partition in ['training', 'validation']:
            for metric in ['mAP50', 'mAP50_95']:
                values = [100*r[partition][metric] for r in rows]
                point[partition+'_'+metric] = {'mean_pp': statistics.mean(values),
                    'sample_sd_pp': statistics.stdev(values) if len(values)>1 else None}
        summary.append(point)
    common.write(target, {'identity': identity, 'epochs': summary,
        'per_seed_selection': {key:value['selection'] for key,value in records.items()},
        'note': 'Later epochs include only seeds still training; counts vary after early stopping. Official test does not select epochs.'})
