from types import SimpleNamespace
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import combine_probabilities, make_views, predicted_class_indices
from datasets import (CIFAR10_CLASSES,CIFAR100_CLASSES,CORRUPTIONS,
                      load_cifar_c_labels, stratified_indices)
from run_experiment import ViewsDataset, evaluate_condition, summarize


def test_class_names_and_corruptions():
    assert len(CIFAR10_CLASSES)==10
    assert len(CIFAR100_CLASSES)==100
    assert len(set(CIFAR100_CLASSES))==100
    assert len(CORRUPTIONS)==15


def test_entropy_weights_are_normalized_and_prefer_lower_entropy():
    p=torch.tensor([[[.99,.01],[.50,.50],[.80,.20]]],dtype=torch.float64)
    weighted,w,h,equal=combine_probabilities(p,tau=1.0)
    assert w.shape==(1,3)
    assert abs(float(w.sum())-1)<1e-9
    assert float(h[0,0])<float(h[0,2])<float(h[0,1])
    assert float(w[0,0])>float(w[0,2])>float(w[0,1])
    assert torch.allclose(weighted.sum(dim=-1), torch.ones(1,dtype=torch.float64))
    assert torch.allclose(equal, p.mean(dim=1))


def test_same_probabilities_produce_uniform_view_weights():
    p=torch.tensor([[[.2,.8],[.2,.8],[.2,.8]]])
    weighted,w,h,uniform=combine_probabilities(p)
    assert torch.allclose(w,torch.full((1,3),1/3))
    assert torch.allclose(weighted,uniform)


def test_one_hot_entropy_no_nan():
    p=torch.tensor([[[1.,0.],[0.,1.],[1.,0.]]])
    weighted,w,h,equal=combine_probabilities(p)
    assert torch.isfinite(h).all()
    assert torch.allclose(h,torch.zeros_like(h))
    assert torch.allclose(w,torch.full((1,3),1/3))


def test_median_replaces_impulse_autocontrast_stretches():
    values = np.ones((9,9,3),dtype=np.uint8)*100
    values[4,4,:]=255
    original,auto,median=make_views(Image.fromarray(values))
    assert np.asarray(original)[4,4,0]==255
    assert np.asarray(median)[4,4,0]==100
    assert np.asarray(auto)[0,0,0]==0
    assert np.asarray(auto)[4,4,0]==255


def test_stratification_deterministic():
    labels=np.repeat(np.arange(10),1000)
    a=stratified_indices(labels,1000,seed=7)
    b=stratified_indices(labels,1000,seed=7)
    assert len(a)==1000 and np.array_equal(a,b)
    assert np.all(np.bincount(labels[a])==100)


def test_cifar_labels_50000_repeated(tmp_path):
    labels=np.tile(np.arange(10).repeat(1000),5)
    np.save(tmp_path/'labels.npy',labels)
    got=load_cifar_c_labels(tmp_path)
    assert len(got)==10000
    assert np.array_equal(got,labels[:10000])


class MockCLIP:
    device=torch.device("cpu")
    @staticmethod
    def preprocess(im):
        arr=np.array(im).transpose(2,0,1).copy()
        return torch.from_numpy(arr).float()/255
    def class_probabilities(self, batch_views, class_temperature):
        b=batch_views.shape[0]
        # Three non-identical view predictions for two classes.
        v=torch.tensor([[.9,.1],[.4,.6],[.8,.2]],dtype=torch.float32)
        return v[None].expand(b,3,2)


def test_offline_pipeline_and_summary(tmp_path):
    images=np.zeros((6,32,32,3),dtype=np.uint8)
    labels=np.array([0,0,0,0,1,1])
    selected=np.arange(6)
    ds=ViewsDataset(images,selected,labels,MockCLIP.preprocess)
    args=SimpleNamespace(batch_size=2,workers=0,class_temperature=1.,tau=1.)
    result,speed,sample=evaluate_condition(ds,MockCLIP(),args,'cifar10','fog',1)
    assert len(result)==6
    assert all(col in result for col in ("correct_original","correct_equal_average","correct_entropy_weighted"))
    assert np.allclose(result[["weight_original","weight_autocontrast","weight_median"]].sum(axis=1),1)
    assert sample.shape==(2,3,3,32,32)
    assert speed["image_count"]==6
    tables=summarize(result,tmp_path)
    assert (tmp_path/'by_corruption_and_severity.csv').exists()
    assert not (tmp_path/'accuracy_drop_vs_clean.csv').exists()
    assert tables["summary_corrupted"].shape[0]==5


def test_openclip_interface_with_offline_test_double(monkeypatch):
    import types
    from core import FrozenCLIP

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit_scale=torch.nn.Parameter(torch.tensor(2.0))
        def encode_text(self, tokens):
            return tokens.float()
        def encode_image(self, images):
            mean=images.mean(dim=(1,2,3))
            return torch.stack([mean,1-mean,mean*.5,torch.ones_like(mean)*.25],dim=1)
    fake_open_clip = types.SimpleNamespace(
        create_model_and_transforms=lambda model_name,pretrained: (FakeModel(),None,MockCLIP.preprocess),
        get_tokenizer=lambda model_name: lambda prompts: torch.eye(len(prompts),4),
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)
    model=FrozenCLIP.load(["horse","dog"],device="cpu")
    img=Image.fromarray(np.full((32,32,3),100,dtype=np.uint8))
    batch=model.prepare([img])
    prob=model.class_probabilities(batch)
    assert prob.shape==(1,3,2)
    assert torch.allclose(prob.sum(dim=-1),torch.ones(1,3))
    assert not any(p.requires_grad for p in model.model.parameters())
