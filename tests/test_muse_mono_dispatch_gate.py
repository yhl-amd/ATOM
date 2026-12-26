# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The prebuilt Muse mono runtime's public dispatch gate: a non-3.12 or
non-x86_64 interpreter leaves the model untouched; the supported platform
delegates to the prebuilt ``_dispatch`` module."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

DISPATCH = (
    Path(__file__).resolve().parents[1]
    / "atom"
    / "models"
    / "muse_mono"
    / "dispatch.py"
)


def _load_gate():
    spec = importlib.util.spec_from_file_location("muse_mono_dispatch_gate", DISPATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def gate():
    return _load_gate()


@pytest.mark.parametrize(
    "version, machine",
    [
        ((3, 11, 9), "x86_64"),
        ((3, 13, 0), "x86_64"),
        ((3, 12, 3), "aarch64"),
    ],
)
def test_other_interpreter_or_arch_returns_the_model(
    monkeypatch, gate, version, machine
):
    model = object()
    monkeypatch.setattr(gate, "sys", types.SimpleNamespace(version_info=version))
    monkeypatch.setattr(
        gate, "platform", types.SimpleNamespace(machine=lambda: machine)
    )
    out = gate.install_mono_decode(model, object(), object(), metadata_builder=None)
    assert out is model


def test_supported_platform_delegates_to_the_prebuilt_dispatch(monkeypatch, gate):
    calls = {}
    sentinel = object()

    def install(model, atom_config, drafter, *, metadata_builder=None):
        calls["args"] = (model, atom_config, drafter, metadata_builder)
        return sentinel

    fake = types.ModuleType("atom.models.muse_mono._dispatch")
    fake.install_mono_decode = install
    parent = types.ModuleType("atom")
    parent.__path__ = []
    models = types.ModuleType("atom.models")
    models.__path__ = []
    package = types.ModuleType("atom.models.muse_mono")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "atom", parent)
    monkeypatch.setitem(sys.modules, "atom.models", models)
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono", package)
    monkeypatch.setitem(sys.modules, "atom.models.muse_mono._dispatch", fake)
    monkeypatch.setattr(gate, "sys", types.SimpleNamespace(version_info=(3, 12, 3)))
    monkeypatch.setattr(
        gate, "platform", types.SimpleNamespace(machine=lambda: "x86_64")
    )
    model, config, drafter, builder = object(), object(), object(), object()
    out = gate.install_mono_decode(model, config, drafter, metadata_builder=builder)
    assert out is sentinel
    assert calls["args"] == (model, config, drafter, builder)
