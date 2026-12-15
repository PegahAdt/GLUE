r"""Each stage's restored epoch must come from that stage's own directory."""
import importlib.util
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[3] / "thesis_exp" / "ablation2x2"


@pytest.mark.parametrize("module", ["train", "summarize"])
def test_restored_epoch_is_per_stage(tmp_path, module):
    spec = importlib.util.spec_from_file_location(f"abl_{module}", SRC / f"{module}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for stage, epochs in (("pretrain", (9, 33, 35)), ("fine-tune", (9, 21, 25))):
        (tmp_path / stage).mkdir()
        for e in epochs:
            (tmp_path / stage / f"checkpoint_{e}.pt").touch()
    assert mod.restored_epoch(tmp_path / "pretrain") == 35
    assert mod.restored_epoch(tmp_path / "fine-tune") == 25  # numeric, not lexicographic
    (tmp_path / "empty").mkdir()
    assert mod.restored_epoch(tmp_path / "empty") is None
