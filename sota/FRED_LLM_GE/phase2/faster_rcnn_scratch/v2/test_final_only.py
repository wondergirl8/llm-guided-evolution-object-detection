import pickle

import pytest

from . import common, genome, final_only, workflow
from .worker import task_epochs
from sota.FRED_LLM_GE.phase1_detection import final_eval


@pytest.fixture
def configured(tmp_path):
    source, run, p = make_configured(tmp_path)
    state = common.read(run / 'state.json')
    selected = common.read(run / 'protocol.json')['selected_architecture']
    for seed in p['final_seeds']:
        name = f'final_000_s{seed:02d}'
        workflow.add_task(run, state, name, 'final', selected['genes'], seed=seed)
        state['final_tasks'].append(name)
    state['stage'] = 'final_training'
    common.write(run / 'state.json', state)
    return source, run, p


def make_configured(tmp_path, final_seeds=None):
    source, run = tmp_path / 'source', tmp_path / 'final'
    genes = dict(genome.stock(1280), fpn_channels=128)
    model = 'g05_slot4_p01'
    fitness = [.8508911053325305, .42789081355376557, 28957013]
    common.write(source / 'tasks' / model / 'result.json', {
        'fitness': fitness, 'status': 'complete', 'candidate_hash': genome.candidate_identity(genes)})
    (source / 'tasks' / model / 'source.py').write_text(genome.render(genes))
    common.write(source / 'state.json', {'stage': 'stopped', 'tasks': {
        model: {'status': 'complete', 'spec': {'genes': genes}}}})
    (source / 'STOP').touch()
    common.write(source / 'manifest.json', {'source': 'unchanged'})
    membership = {'final_train': [['1', 'train'], ['2', 'test']], 'test': [['3', 'test']]}
    common.write(source / 'protocol.json', membership)
    (source / 'checkpoints').mkdir()
    (source / 'checkpoints/global_gen_8.pkl').write_bytes(pickle.dumps({
        'GLOBAL_DATA': {model: {'fitness': fitness}}}))
    protocol = dict(membership, train_frame_step=5, train_root='/verified/final_train_step5', epochs=20)
    p, _ = final_only.configure(protocol, source, model, 50, 8, final_seeds=final_seeds)
    common.write(run / 'protocol.json', p)
    common.write(run / 'manifest.json', {'protocol_sha256': common.json_sha(run / 'protocol.json')})
    final_only.initialize(run)
    return source, run, p


def test_final_only_fifty_epochs_thirty_fresh_seeds_and_cutoff_authorization(configured):
    source, run, p = configured
    state = common.read(run / 'state.json')
    assert p['final_epochs'] == 50 and p['epochs'] == 20
    assert p['widths'] == [1280] and p['final_train_frame_step'] == 5
    assert state['generation'] == 8 and len(state['final_tasks']) == 30
    assert {state['tasks'][name]['spec']['seed'] for name in state['final_tasks']} == set(range(1, 31))
    assert state['tasks']['smoke']['spec']['kind'] == 'smoke'
    for name in state['final_tasks']:
        task = state['tasks'][name]
        assert task_epochs(p, task['spec']) == 50
        assert final_eval.faster_rcnn_command(run, name)[-1] == name
    assert task_epochs(p, {'kind': 'search'}) == 20
    assert not list(run.rglob('*.pt'))
    assert common.read(source / 'state.json')['stage'] == 'stopped'


@pytest.mark.parametrize('field,value', [('final_epochs', 20), ('selection_generation', 20), ('final_seeds', [0])])
def test_final_only_authorization_cannot_change_recipe(configured, field, value):
    _, run, _ = configured
    path = run / 'authorization.json'
    data = common.read(path)
    data[field] = value
    common.write(path, data)
    with pytest.raises(ValueError, match='authorization'):
        final_eval.faster_rcnn_command(run, 'final_000_s01')


def test_final_selection_model_and_source_are_protected(configured):
    _, run, _ = configured
    path = run / 'finalists.json'
    selected = common.read(path)
    selected['finalists'][0]['search_id'] = 'another_model'
    common.write(path, selected)
    with pytest.raises(ValueError, match='architecture'):
        final_eval.faster_rcnn_command(run, 'final_000_s01')


def test_final_only_launches_two_workers_and_never_proposes(configured):
    from .test_v2 import Scheduler
    _, run, _ = configured
    scheduler = Scheduler()
    state = common.read(run / 'state.json')
    workflow.advance(run, state, scheduler)
    assert {r[1] for r in scheduler.submissions} == {'worker'}
    assert [r[2] for r in scheduler.submissions] == state['final_tasks'][:2]
    assert state['stage'] == 'final_training'


def test_final_only_smokes_before_submitting_seeds(tmp_path):
    from .test_v2 import Scheduler
    from .worker import task_identity
    _, run, _ = make_configured(tmp_path, final_seeds=[5, 6])
    state = common.read(run / 'state.json')
    assert state['stage'] == 'smoke'
    assert list(state['tasks']) == ['smoke']
    assert state['final_tasks'] == []
    scheduler = Scheduler()
    workflow.advance(run, state, scheduler)
    assert scheduler.submissions == [('smoke_a0', 'worker', 'smoke', None)]

    manifest = common.read(run / 'manifest.json')
    manifest.update(source_hashes={}, data_hashes={}, detector_versions={})
    common.write(run / 'manifest.json', manifest)
    task = common.read(run / 'tasks/smoke/task.json')
    identity = task_identity(run, task, manifest)
    common.write(run / 'tasks/smoke/result.json', {'status': 'complete', 'identity': identity})
    scheduler.states['1'] = 'COMPLETED'
    state = common.read(run / 'state.json')
    workflow.advance(run, state, scheduler)
    assert state['stage'] == 'final_training'
    assert state['final_tasks'] == ['final_000_s05', 'final_000_s06']
    assert [record[2] for record in scheduler.submissions[1:]] == state['final_tasks']


def test_final_only_smoke_uses_exact_selected_model_source():
    from pathlib import Path
    from .worker import smoke_cases
    source = Path(__file__).resolve().parents[1] / 'selected_model/g05_slot0_p01/source.py'
    genes = genome.parse(source.read_text())
    protocol = {'experiment': 'final_only',
                'selected_architecture': {'search_id': 'g05_slot0_p01', 'genes': genes}}
    assert smoke_cases(protocol) == [genes]


def test_fifty_epoch_budget_survives_exact_batch_resume():
    import torch
    from types import SimpleNamespace
    from .test_v2 import Toy
    from .training import train, Paused
    args = SimpleNamespace(epochs=50, batch_size=2, lr=.0025, momentum=.9, weight_decay=.0001)
    data = {'images': [0, 1]}
    saved = []
    model = Toy()
    prepare = lambda model, data, indices, training: {'indices': indices}
    with pytest.raises(Paused):
        train(model, data, args, prepare=prepare, progress_callback=lambda s: saved.append(s),
              should_stop=lambda: len(saved) >= 2, checkpoint_steps=1)
    restored = Toy()
    train(restored, data, args, prepare=prepare, resume_state=saved[-1],
          progress_callback=lambda s: saved.append(s))
    assert saved[-1]['epoch'] == 50
    assert saved[-1]['steps'] == 50


def test_only_identical_previously_verified_exports_can_skip_duplicate_setup_scan(tmp_path):
    root, source = tmp_path / 'data', tmp_path / 'source'
    marker = root / 'done/1.json'
    common.write(marker, {'sequence': '1', 'hf_folder': 'train', 'frame_step': 5,
                          'frames': 1, 'records': [{'name': '1_1'}], 'size': [1280, 720]})
    common.write(source / 'manifest.json', {'data_hashes': {str(marker): common.sha(marker)}})
    exports = [(root, [('1', 'train')], 5)]
    final_only.verify_reused_exports(exports, source)
    with pytest.raises(ValueError, match='identity'):
        final_only.verify_reused_exports([(root, [('1', 'train')], 50)], source)
    common.write(marker, {'changed': True})
    with pytest.raises(ValueError, match='previously verified'):
        final_only.verify_reused_exports(exports, source)


def test_fresh_fixed_fifteen_epoch_seed_batch(configured):
    source,_,previous=configured
    base=dict(previous,train=[['1','train']],validation=[['2','test']],prior_test_exposure='Fixture history')
    p,_=final_only.configure(base,source,'g05_slot4_p01',15,8,
                            final_seeds=[5,6,7,8,9,10],training_subset='152')
    assert p['final_epochs']==15 and p['final_seeds']==[5,6,7,8,9,10]
    assert p['final_train']==base['train'] and 'epoch_monitoring' not in p
    assert p['final_train_frame_step']==5
    with pytest.raises(ValueError,match='distinct'):
        final_only.configure(base,source,'g05_slot4_p01',15,8,final_seeds=[5,5])


def test_fresh_fixed_fifty_epoch_loss_batch(configured):
    source,_,previous=configured
    base=dict(previous,train=[['1','train']],validation=[['2','test']],prior_test_exposure='Fixture history')
    p,_=final_only.configure(base,source,'g05_slot4_p01',50,8,
        final_seeds=[3,4],training_subset='152',epoch_losses=True)
    assert p['final_epochs']==50 and p['final_seeds']==[3,4]
    assert p['epoch_losses'] and p['record_epoch_map']
    assert 'epoch_monitoring' not in p and p['final_train']==base['train']


@pytest.mark.parametrize('model,params', [('g05_slot0_p01', 38000725), ('g05_slot4_p01', 28957013)])
def test_published_fixed50_requires_no_private_search_run(tmp_path, model, params):
    from .cli import PUBLISHED_CUTOFF

    protocol = dict(train_frame_step=5, train_root='/local/final_train_step5',
                    train=[['1', 'train']], prior_test_exposure='Fixture history')
    options = dict(source_run=None, model_id=model, epochs=50, cutoff=8, final_seeds=[5, 6],
                   training_subset='152', epoch_losses=True, published_archive=PUBLISHED_CUTOFF)
    p, source_paths = final_only.configure(protocol, **options)
    result_path = PUBLISHED_CUTOFF.parents[2] / 'selected_model' / model / 'result.json'
    assert set(source_paths) == {PUBLISHED_CUTOFF / f'{model}.py',
                                 PUBLISHED_CUTOFF / 'manifest.json', result_path}
    assert p['selected_architecture']['candidate_hash'] == common.read(result_path)['candidate_hash']
    assert p['expected_params'] == params
    assert p['final_seeds'] == [5, 6] and p['final_epochs'] == 50
    assert p['final_train'] == protocol['train'] and 'epoch_monitoring' not in p
    assert p['epoch_losses'] and p['record_epoch_map']
    run = tmp_path / 'run'
    common.write(run / 'protocol.json', p)
    final_only.initialize(run)
    state = common.read(run / 'state.json')
    assert state['stage'] == 'smoke' and not state['final_tasks']
    workflow.add_task(run, state, 'final_000_s05', 'final', p['selected_architecture']['genes'], seed=5)
    state.update(stage='final_training', final_tasks=['final_000_s05'])
    common.write(run / 'state.json', state)
    common.write(run / 'manifest.json', {'protocol_sha256': common.json_sha(run / 'protocol.json')})
    assert final_eval.faster_rcnn_command(run, 'final_000_s05')[-1] == 'final_000_s05'
    with pytest.raises(ValueError, match='fresh fixed-50'):
        final_only.configure(protocol, **dict(options, validation_patience=5))
