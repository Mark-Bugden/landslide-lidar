"""Tests for `landslide.improve.model`: the in-memory arch config, ResNet-34 with the replication's conv1 rule, and
head dropout as a training-only pre-hook that leaves R0's network and every state dict unchanged."""

from __future__ import annotations

import pytest
import torch

import improve_synth as SY
from landslide.improve import model as M
from landslide.model import build_model, conv1_from_rgb, load_checkpoint
from landslide.paths import Paths


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    return {"resnet18": SY.fake_weights(d / "a.pth"), "resnet34": SY.fake_weights(d / "b.pth", "resnet34")}


def x(n=4):
    return torch.randn(n, SY.N_CH, SY.PX, SY.PX, generator=torch.Generator().manual_seed(5))


def test_arch_config():
    base, icfg = SY.BASE, SY.ICFG
    c18 = M.arch_config(base, icfg, "resnet18")
    assert c18 == base  # the replication's network: nothing changes
    c34 = M.arch_config(base, icfg, "resnet34")
    assert c34["model"]["arch"] == "resnet34" and c34["sources"]["weights"]["file"] == "resnet34-b627a593.pth"
    assert base["model"]["arch"] == "resnet18"  # the base config is not modified
    assert M.weights_path(base, icfg, "resnet34", Paths()).name == "resnet34-b627a593.pth"
    with pytest.raises(KeyError):
        M.arch_config(base, icfg, "resnet50")
    bad = SY.improve_cfg()
    bad["weights"]["resnet18"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differ"):
        M.arch_config(base, bad, "resnet18")


def test_r0_network_is_the_replication_network(weights):
    torch.manual_seed(0)
    a = M.build(SY.base_cfg(), SY.ICFG, "resnet18", weights["resnet18"], 0.0)
    torch.manual_seed(0)
    b = build_model(SY.base_cfg(), weights["resnet18"])
    assert not a.fc._forward_pre_hooks
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def test_resnet34_uses_the_conv1_rule(weights):
    net = M.build(SY.base_cfg(), SY.ICFG, "resnet34", weights["resnet34"])
    sd = torch.load(weights["resnet34"], weights_only=True)
    assert torch.equal(net.conv1.weight, conv1_from_rgb(sd["conv1.weight"], SY.N_CH))
    assert torch.equal(net.layer4[2].conv2.weight, sd["layer4.2.conv2.weight"])  # ResNet-34 has 3 blocks in layer4
    assert net.fc.out_features == 1
    assert net(x()).shape == (4, 1)


def test_head_dropout_only_in_training(weights):
    torch.manual_seed(0)
    net = M.build(SY.base_cfg(), SY.ICFG, "resnet18", weights["resnet18"], 0.3)
    torch.manual_seed(0)
    plain = M.build(SY.base_cfg(), SY.ICFG, "resnet18", weights["resnet18"], 0.0)
    assert net.state_dict().keys() == plain.state_dict().keys()
    net.eval(), plain.eval()
    with torch.no_grad():
        assert torch.equal(net(x()), plain(x()))  # no dropout in evaluation
    net.train()
    with torch.no_grad():
        a, b = net(x()), net(x())
    assert not torch.equal(a, b)  # dropout draws a new mask each call
    with pytest.raises(ValueError):
        M.add_head_dropout(plain, 1.0)


def test_load_reads_any_configuration(weights, tmp_path):
    net = M.build(SY.base_cfg(), SY.ICFG, "resnet34", weights["resnet34"], 0.3)
    p = tmp_path / "best.pt"
    torch.save({"state_dict": net.state_dict(), "arch": "resnet34"}, p)
    back, info = M.load(p, SY.base_cfg(), SY.ICFG)
    assert info["arch"] == "resnet34" and not back.training
    net.eval()
    with torch.no_grad():
        assert torch.equal(back(x()), net(x()))
    with pytest.raises(RuntimeError):  # the replication's loader alone would build the wrong network
        load_checkpoint(p, SY.base_cfg())
