import copy
from types import SimpleNamespace
import pytest
import torch
from . import common,loss_epochs,training
from .worker import task_epochs
from .test_v2 import Toy


def test_task1_epoch_budgets():
    p={'final_epochs':100,'seed_epoch_budgets':{'1':100,'3':50}}
    assert task_epochs(p,{'kind':'final','seed':1})==100
    assert task_epochs(p,{'kind':'final','seed':3})==50


def test_historical_loss_gap_is_not_fabricated(tmp_path,monkeypatch):
    model=Toy();args=SimpleNamespace(epochs=51,batch_size=2,lr=.0025,momentum=.9,weight_decay=.0001)
    saved=[]
    def save(s):saved.append(copy.deepcopy(s));torch.save(s,tmp_path/'training.pt')
    def train(m,d,a,**kw):return training.train(m,d,a,prepare=lambda m,d,i,t:{'indices':i},**kw)
    train(model,{'images':[0,1]},SimpleNamespace(**dict(vars(args),epochs=49)),progress_callback=save)
    common.write(tmp_path/'loss_history_origin.json',{'completed_epochs_without_loss':49})
    monkeypatch.setattr(loss_epochs,'train',train)
    monkeypatch.setattr(loss_epochs,'plot',lambda *_:None)
    monkeypatch.setattr(loss_epochs,'evaluate_partition',lambda *a:{'loss':.1})
    p={'final_train_root':'x','final_train':[('1','train')],'validation_root':'y','validation':[('2','train')]}
    result=loss_epochs.train_with_losses(tmp_path,tmp_path,model,{'images':[0,1]},args,saved[-1],{'img_width':1280},p,'new',save,lambda:False)
    assert result['completed_epochs']==51
    assert [r['epoch'] for r in common.read(tmp_path/'loss_curves.json')['rows']]==[50,51]
