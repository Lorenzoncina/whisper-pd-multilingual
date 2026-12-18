"""DEVICE=auto must pick the GPU only when the installed torch build can run on it."""

from __future__ import annotations

import pytest
import torch

from parkinson_classifier_service import cuda_supported, resolve_device

# The kernels of the torch 2.15.0+cu132 build
CU132_ARCHS = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]


def fake_gpu(monkeypatch, capability, archs=CU132_ARCHS, available=True):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=0: capability)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: archs)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=0: "Fake GPU")


@pytest.mark.parametrize("capability", [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)])
def test_supported_gpus_use_cuda(monkeypatch, capability):
    fake_gpu(monkeypatch, capability)       # T4, A100, A40, L40S/RTX 4090 (sm_89 runs sm_86 code), H100, RTX 50
    assert cuda_supported()
    assert resolve_device("auto") == "cuda"


@pytest.mark.parametrize("capability", [(6, 0), (7, 0), (13, 0)])
def test_unsupported_gpus_fall_back_to_cpu(monkeypatch, capability):
    fake_gpu(monkeypatch, capability)       # P100, V100, a GPU newer than the build
    assert not cuda_supported()
    assert resolve_device("auto") == "cpu"


def test_ptx_runs_on_newer_gpus(monkeypatch):
    fake_gpu(monkeypatch, (13, 0), archs=["sm_90", "compute_120"])
    assert cuda_supported()


def test_no_gpu(monkeypatch):
    fake_gpu(monkeypatch, (8, 6), available=False)
    assert resolve_device("auto") == "cpu"


def test_explicit_device_is_kept(monkeypatch):
    fake_gpu(monkeypatch, (7, 0))
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("cpu") == "cpu"
