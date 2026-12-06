import copy
from types import SimpleNamespace
import pytest
import torch
from . import loss_epochs,training,common
from .test_v2 import Toy,seed


def test_weighted_loss_not_last_batch():
    assert loss_epochs.mean_losses([{'samples':2,'sums':{'loss':4.}}, {'samples':1,'sums':{'loss':8.}}])=={'loss':4.}
    with pytest.raises(ValueError):loss_epochs.mean_losses([])


def test_fifty_epochs_no_early_stopping_and_resume(tmp_path,monkeypatch):
    seed();model=Toy();saved=[]
    args=SimpleNamespace(epochs=50,batch_size=2,lr=.0025,momentum=.9,weight_decay=.0001)
    protocol={'final_train_root':'train','final_train':[('1','train')], 'validation_root':'val','validation':[('2','train')]}
    def save(state):
        saved.append(copy.deepcopy(state));torch.save(state,tmp_path/'training.pt')
    def train(m,d,a,**kw):
        return training.train(m,d,a,prepare=lambda m,d,i,t:{'indices':i},**kw)
    monkeypatch.setattr(loss_epochs,'train',train)
    monkeypatch.setattr(loss_epochs,'plot',lambda *_:None)
    def score(*a):
        torch.rand(3)
        return {'loss':.5}
    monkeypatch.setattr(loss_epochs,'evaluate_partition',score)
    with pytest.raises(training.Paused):
        loss_epochs.train_with_losses(tmp_path,tmp_path,model,{'images':[0,1]},args,None,{'img_width':1280},protocol,'id',save,lambda:len(saved)>=3)
    result=loss_epochs.train_with_losses(tmp_path,tmp_path,model,{'images':[0,1]},args,saved[-1],{'img_width':1280},protocol,'id',save,lambda:False)
    assert result['completed_epochs']==50 and len(common.read(tmp_path/'loss_curves.json')['rows'])==50
