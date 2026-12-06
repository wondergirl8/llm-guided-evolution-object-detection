"""Validation selection, interruption recovery, and data-leakage contracts."""
import copy
from types import SimpleNamespace

import pytest
import torch

from . import common, monitoring, training
from .test_v2 import Toy, seed


def row(epoch, score):
    return {'epoch': epoch, 'training': {'mAP50': .8, 'mAP50_95': .5},
            'validation': {'mAP50': .7, 'mAP50_95': score}}


def test_patience_five_strict_ties_and_recovery():
    rows = [row(i+1, s) for i, s in enumerate([.2, .3, .3, .29, .28, .29])]
    assert monitoring.decision(rows, 5) == {'best_epoch': 2, 'bad_epochs': 4, 'stop': False}
    assert monitoring.decision(rows+[row(7, .3)], 5)['stop']
    assert monitoring.decision(rows+[row(7, .31)], 5) == {'best_epoch': 7, 'bad_epochs': 0, 'stop': False}
    with pytest.raises(ValueError):
        monitoring.decision([row(1, float('nan'))], 5)


def test_disjoint_monitoring_memberships():
    p = dict(final_train=[(str(i), 'train') for i in range(152)],
             validation=[(str(i), 'train') for i in range(152,172)],
             test=[(str(i), 'test') for i in range(172,231)],
             epoch_monitoring={'metric': 'validation_mAP50_95', 'patience': 5,
                              'training_scores': 'full_training_partition', 'min_delta': 0.0})
    monitoring.validate_protocol(p)
    p['final_train'][0] = p['validation'][0]
    with pytest.raises(ValueError, match='disjoint'):
        monitoring.validate_protocol(p)


@pytest.mark.parametrize('pause_scoring', [False, True])
def test_epoch_scoring_resume_and_selected_weights(pause_scoring):
    seed()
    model = Toy()
    args = SimpleNamespace(epochs=50, batch_size=2, lr=.0025, momentum=.9, weight_decay=.0001)
    durable = {'state': None, 'rows': [], 'best': None}
    seen = []
    pause = [pause_scoring]
    def load(state):
        if state is not None:
            model.load_state_dict(state['state_dict'])
        return copy.deepcopy(state or durable['state'])
    def train(target, state):
        training.train(model, {'images': [0, 1]}, SimpleNamespace(**dict(vars(args), epochs=target)),
            prepare=lambda m, d, indices, t: {'indices': indices}, resume_state=state,
            progress_callback=lambda s: durable.update(state=copy.deepcopy(s)))
    def score(epoch, state):
        if pause[0] and epoch == 3:
            pause[0] = False
            raise training.Paused('interrupted scoring')
        seen.append(epoch)
        # Scoring can consume RNG, but must not change subsequent SGD draws.
        torch.rand(7)
        return {'training': {'mAP50': .9, 'mAP50_95': .7},
                'validation': {'mAP50': .8, 'mAP50_95': .4 if epoch == 2 else .3}}
    def save_best(state, r):
        durable['best'] = (r['epoch'], copy.deepcopy(model.state_dict()))
    def best(epoch):
        assert durable['best'][0] == epoch
        model.load_state_dict(durable['best'][1])
    def run():
        return monitoring.run_epochs(model, args, resume_state=durable['state'], load_state=load,
            train_epoch=train, score_epoch=score, save_best=save_best, load_best=best,
            read_history=lambda: copy.deepcopy(durable['rows']),
            write_history=lambda rows, selected: durable.update(rows=copy.deepcopy(rows)),
            should_stop=lambda: False)
    if pause_scoring:
        with pytest.raises(training.Paused):
            run()
    stats = run()
    assert stats['completed_epochs'] == 7 and stats['selected_epoch'] == 2
    assert stats['stopped_early'] and seen == list(range(1,8))
    assert torch.equal(model.weight, durable['best'][1]['weight'])


def test_resume_after_epoch_checkpoint_scores_before_training():
    model = Toy()
    checkpoint = {'epoch': 1, 'order': None, 'training_seconds': 10}
    events = []
    best = []
    result = monitoring.run_epochs(model, SimpleNamespace(epochs=1), resume_state=checkpoint,
        load_state=lambda s: s, train_epoch=lambda *_: pytest.fail('Epoch was repeated'),
        score_epoch=lambda e, s: dict(events.append('score') or {k:v for k,v in row(e,.4).items() if k != 'epoch'}),
        save_best=lambda s,r: best.append(r['epoch']), load_best=lambda e: events.append('load_best'),
        read_history=lambda: [], write_history=lambda r,s: events.append('commit'),
        should_stop=lambda: False)
    assert events == ['score', 'commit', 'load_best'] and best == [1]
    assert result['selected_epoch'] == 1


def test_monitoring_does_not_change_training_rng():
    seed()
    initial = training.capture_rng()
    model = Toy()
    checkpoint = {'epoch': 1, 'order': None, 'training_seconds': 10}
    def score(*_):
        import random
        import numpy as np
        torch.rand(10); random.random(); np.random.rand()
        return {'training': {'mAP50': .8, 'mAP50_95': .5},
                'validation': {'mAP50': .7, 'mAP50_95': .4}}
    monitoring.run_epochs(model, SimpleNamespace(epochs=1), resume_state=checkpoint,
        load_state=lambda s:s, train_epoch=lambda *_: None, score_epoch=score,
        save_best=lambda *_:None, load_best=lambda *_:None, read_history=lambda:[],
        write_history=lambda *_:None, should_stop=lambda:False)
    after = training.capture_rng()
    assert torch.equal(initial['cpu'], after['cpu'])
    assert initial['python'] == after['python']
    assert (initial['numpy'][1] == after['numpy'][1]).all()


def test_missing_checkpoint_cannot_restart_completed_history():
    with pytest.raises(ValueError, match='Missing or stale'):
        monitoring.run_epochs(Toy(), SimpleNamespace(epochs=50), resume_state=None,
            load_state=lambda *_:None, train_epoch=lambda *_:None, score_epoch=lambda *_:None,
            save_best=lambda *_:None, load_best=lambda *_:None,
            read_history=lambda:[row(1,.4)], write_history=lambda *_:None, should_stop=lambda:False)


def test_cross_seed_distribution_records_counts_and_sd(tmp_path):
    common.write(tmp_path/'tasks/seed1/learning_curves.json', {'identity':'x','rows':[row(1,.3),row(2,.4)],'selection':{'best_epoch':2}})
    common.write(tmp_path/'tasks/seed2/learning_curves.json', {'identity':'y','rows':[row(1,.5)],'selection':{'best_epoch':1}})
    monitoring.aggregate(tmp_path)
    r=common.read(tmp_path/'reports/learning_curve_statistics.json')
    assert r['epochs'][0]['n_seeds']==2
    assert r['epochs'][0]['validation_mAP50_95']['mean_pp']==40
    assert r['epochs'][1]['n_seeds']==1
    assert r['epochs'][1]['validation_mAP50_95']['sample_sd_pp'] is None


def test_monitored_profile_preserves_official_membership_and_seed_authorization(configured):
    from . import final_only
    source, _, previous = configured
    training = [(str(i), 'train') for i in range(152)]
    validation = [(str(i), 'train') for i in range(152,172)]
    official_test = [(str(i), 'test') for i in range(172,231)]
    membership = {'final_train': training+validation, 'test': official_test}
    common.write(source/'protocol.json', membership)
    base = dict(previous, **membership, train=training, validation=validation)
    p, _ = final_only.configure(base, source, 'g05_slot4_p01', 50, 8, validation_patience=5)
    assert p['final_train']==training and p['validation']==validation
    assert p['test']==official_test and p['final_seeds']==list(range(1,31))
    assert p['final_train_frame_step']==5 and p['final_epochs']==50
    monitoring.validate_protocol(p)


from .test_final_only import configured  # Reuse the isolated stopped-archive fixture.
