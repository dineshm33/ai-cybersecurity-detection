import copy

import pytest

from threatdetect.config import load_config
from threatdetect.train import train


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    """A fast config: small data, small forests, outputs in a temp dir."""
    cfg = copy.deepcopy(load_config())
    root = tmp_path_factory.mktemp("run")
    cfg["data"]["n_samples"] = 12000
    cfg["model"]["classifier"]["n_estimators"] = 60
    cfg["model"]["anomaly"]["n_estimators"] = 60
    cfg["paths"] = {"model_dir": str(root / "models"), "report_dir": str(root / "reports")}
    return cfg


@pytest.fixture(scope="session")
def trained(small_cfg):
    metrics = train(small_cfg)
    return small_cfg, metrics, f"{small_cfg['paths']['model_dir']}/detector.joblib"
