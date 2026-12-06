import copy
import pytest
from .continuation import compatible
from .monitoring import decision


def fixture():
    old={'epoch_monitoring':{'patience':5},'final_epochs':50,'train':[1,2], 'server_port':8300}
    new=dict(old,epoch_monitoring={'patience':10},server_port=8400,continuation_from='/old')
    manifest={'detector_versions':{'torch':'same'},'controller_versions':{},'data_hashes':{'data':'same'},
              'source_hashes':{'network.py':'same','sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/v2/monitoring.py':'old'}}
    updated=copy.deepcopy(manifest);updated['source_hashes']['sota/FRED_LLM_GE/phase2/faster_rcnn_scratch/v2/monitoring.py']='new'
    return old,new,manifest,updated


def test_patience_extension_accepts_only_unchanged_training():
    compatible(*fixture())


@pytest.mark.parametrize('change',['epochs','data','backend','dependencies'])
def test_incompatible_training_rejected(change):
    old,new,a,b=fixture()
    if change=='epochs':new['final_epochs']=20
    if change=='data':b['data_hashes']['data']='different'
    if change=='backend':b['source_hashes']['network.py']='different'
    if change=='dependencies':b['detector_versions']['torch']='different'
    with pytest.raises(ValueError):compatible(old,new,a,b)


def test_existing_five_bad_epochs_do_not_stop_ten_patience():
    rows=[{'epoch':i,'validation':{'mAP50_95':.5 if i==7 else .4}} for i in range(1,13)]
    assert decision(rows,5)['stop']
    assert decision(rows,10)=={'best_epoch':7,'bad_epochs':5,'stop':False}


def test_migration_preserves_optimizer_rng_and_cursor_without_test_reuse(tmp_path,monkeypatch):
    import torch
    from . import common, monitoring
    from .continuation import migrate
    from .worker import task_identity
    oldp,newp,a,b=fixture()
    source,target=tmp_path/'old',tmp_path/'new'
    newp['continuation_from']=str(source)
    common.write(source/'state.json',{'stage':'stopped'});(source/'STOP').touch()
    common.write(source/'protocol.json',oldp);common.write(target/'protocol.json',newp)
    a['protocol_sha256']='old';b['protocol_sha256']='new'
    monkeypatch.setattr(common,'verify_run',lambda p:a if p==source else b)
    monkeypatch.setattr(monitoring,'plot_history',lambda *a:None)
    src,dst=source/'tasks/final_000_s01',target/'tasks/final_000_s01'
    task={'seed':1,'kind':'final','genes':{'img_width':1280}}
    for d in [src,dst]:common.write(d/'task.json',task)
    old_id=task_identity(source,task,a)
    saved={'identity':old_id,'initialization':{'seed':1},'epoch':12,'next_position':24,'steps':123,
           'state_dict':{'weight':torch.tensor([1.,2.])},'optimizer':{'momentum':torch.tensor([3.,4.])},
           'rng':{'cpu':torch.get_rng_state()}}
    torch.save(saved,src/'training.pt');common.write(src/'resolved.json',{'initialization':{'seed':1}})
    rows=[{'epoch':i,'training':{'mAP50':.5,'mAP50_95':.4},'validation':{'mAP50':.6,'mAP50_95':.5 if i==7 else .4}} for i in range(1,13)]
    common.write(src/'learning_curves.json',{'identity':old_id,'rows':rows,'selection':monitoring.decision(rows,5)})
    torch.save({'identity':old_id,'epoch':7,'state_dict':saved['state_dict']},src/'best.pt')
    (src/'model.pt').write_bytes(b'old selected checkpoint')
    common.write(src/'predictions/test.json',{'do_not_reuse':True})
    records=migrate(target,source)
    result=torch.load(dst/'training.pt',weights_only=False)
    assert result['epoch']==12 and result['next_position']==24 and result['steps']==123
    assert torch.equal(result['optimizer']['momentum'],saved['optimizer']['momentum'])
    assert torch.equal(result['rng']['cpu'],saved['rng']['cpu'])
    assert torch.equal(result['state_dict']['weight'],saved['state_dict']['weight'])
    assert result['identity']==task_identity(target,task,b)
    assert common.read(dst/'learning_curves.json')['selection']['stop'] is False
    assert not (dst/'model.pt').exists() and not (dst/'predictions').exists()
    assert common.sha(src/'training.pt')==records[0]['source_checkpoint_sha256']


def test_seed_one_patience_twenty_continuation_only():
    old,new,a,b=fixture()
    old.update(final_seeds=list(range(1,31)),epoch_monitoring={'patience':10})
    new.update(final_seeds=[1],epoch_monitoring={'patience':20},resume_held_job={'job':'123'})
    compatible(old,new,a,b)
    new['final_seeds']=[2]
    with pytest.raises(ValueError,match='seed 1'):compatible(old,new,a,b)


def test_held_successor_release_is_authorized_and_respects_cancellation(tmp_path,monkeypatch):
    import subprocess
    from . import common
    from .continuation import release_paused_workflow
    run,source=tmp_path/'extension',tmp_path/'source'
    common.write(run/'protocol.json',{'resume_held_job':{'source_run':str(source),'job':'123'}})
    common.write(source/'control/seed1_pat20_pause.json',{'extension_run':str(run),'held_job':'123'})
    common.write(source/'state.json',{'stage':'final_training'})
    calls=[]
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**k:'JobState=PENDING Reason=JobHeldUser')
    monkeypatch.setattr(subprocess,'check_call',lambda cmd:calls.append(cmd))
    release_paused_workflow(run)
    assert calls==[['scontrol','release','123']]
    (source/'STOP').touch()
    release_paused_workflow(run)
    assert len(calls)==1
    assert common.read(run/'workflow_resumption.json')['state']=='cancelled'


def test_single_seed_final_summary_has_no_variance_or_confidence_interval(tmp_path):
    from . import common,final_only
    common.write(tmp_path/'protocol.json',{'final_epochs':50,'final_seeds':[1],
        'selected_architecture':{'search_id':'g05_slot4_p01'}})
    state={'final_tasks':['seed1'],'tasks':{'seed1':{'status':'complete','spec':{'seed':1},
        'result':{'fitness':[.7,.35,28957013],'checkpoint_sha256':'abc','report':'report',
                  'selected_epoch':15,'trained_epochs':35}}}}
    final_only.summarize(tmp_path,state)
    d=common.read(tmp_path/'reports/final_seed_statistics.json')
    assert d['metrics']['test_mAP50_95']['sample_sd_pp'] is None
    assert d['metrics']['test_mAP50_95']['mean_ci95_pp'] is None
    assert d['samples'][0]['trained_epochs']==35


def test_resumption_waits_for_extension_gpu_to_be_released(tmp_path,monkeypatch):
    import subprocess
    from . import common
    from .slurm import Slurm
    from .continuation import release_paused_workflow
    run,source=tmp_path/'extension',tmp_path/'source'
    common.write(run/'protocol.json',{'resume_held_job':{'source_run':str(source),'job':'123'}})
    common.write(run/'state.json',{'tasks':{'seed1':{'job':'99'}}})
    common.write(source/'state.json',{'stage':'final_training'})
    common.write(source/'control/seed1_pat20_pause.json',{'extension_run':str(run),'held_job':'123'})
    calls=[]
    monkeypatch.setattr(subprocess,'check_output',lambda *a,**k:'JobState=PENDING Reason=JobHeldUser')
    monkeypatch.setattr(subprocess,'check_call',lambda cmd:calls.append(cmd))
    monkeypatch.setattr(Slurm,'state',lambda self,job:'RUNNING')
    assert release_paused_workflow(run) is False and calls==[]
    monkeypatch.setattr(Slurm,'state',lambda self,job:'COMPLETED')
    assert release_paused_workflow(run) is True and calls==[['scontrol','release','123']]
