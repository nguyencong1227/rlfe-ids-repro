import glob, os
import pytest
from rlfe_ids.cli import build_parser, main
from rlfe_ids.config import load_config, run_to_argv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_help_runs():
    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0


@pytest.mark.parametrize("cfg", sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml"))))
def test_configs_parse(cfg):
    c = load_config(cfg)
    if os.path.basename(cfg) == "data.yaml":
        assert "cic17o" in c["datasets"]; return
    assert c["runs"]
    for r in c["runs"]:
        build_parser().parse_args(run_to_argv(r, c.get("defaults")))


def test_dry_run(capsys):
    assert main(["run", os.path.join(ROOT, "configs", "table7_8_rag.yaml"), "--dry-run", "--only", "cic17o_k1_2000"]) == 0
    assert "--k 1 --n 2000" in capsys.readouterr().out
