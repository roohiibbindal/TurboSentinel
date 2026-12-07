"""Neural network architectures, checkpointing, API schemas and JWT security."""
import numpy as np
import pytest
import torch
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.core.security import AuthConfigError, authenticate, create_access_token
from app.schemas.prediction import CycleReading, EngineHistory
from src.training.dl import load_network, predict_proba, save_network, train_network
from src.training.networks import LSTMAttentionClassifier, TemporalCNNClassifier

from ..conftest import BASE


@pytest.mark.parametrize("net", [LSTMAttentionClassifier(7, hidden=16, layers=2), TemporalCNNClassifier(7, 16)])
def test_forward_shape(net):
    out = net(torch.randn(5, 30, 7))
    assert out.shape == (5,)


def test_checkpoint_roundtrip(tmp_path):
    net = LSTMAttentionClassifier(4, hidden=8, layers=1)
    save_network(net, tmp_path / "m.pt")
    loaded = load_network(tmp_path / "m.pt")
    x = np.random.randn(3, 30, 4).astype(np.float32)
    np.testing.assert_allclose(predict_proba(net, x), predict_proba(loaded, x), rtol=1e-5)


def test_training_loop_learns_separable_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600).astype(np.float32)
    X = rng.normal(size=(600, 30, 3)).astype(np.float32)
    X[:, -5:, 0] += y[:, None] * 2.0
    res = train_network(TemporalCNNClassifier(3, 16), X[:400], y[:400], X[400:], y[400:], epochs=6, patience=3,
                        batch_size=64, lr=3e-3, verbose=False)
    assert max(res.history["val_pr_auc"]) > 0.9
    assert len(res.history["train_loss"]) == len(res.history["val_loss"])


def _reading(cycle=1, **over):
    return {"cycle": cycle, "op1": 0.0, "op2": 0.0, "op3": 100.0, **BASE, **over}


def test_cycle_reading_accepts_valid():
    assert CycleReading(**_reading()).s11 == BASE["s11"]


def test_cycle_reading_rejects_out_of_range():
    with pytest.raises(ValidationError, match="s4="):
        CycleReading(**_reading(s4=50.0))


def test_cycle_reading_rejects_unknown_field():
    with pytest.raises(ValidationError):
        CycleReading(**_reading(s99=1.0))


def test_engine_history_requires_increasing_cycles():
    with pytest.raises(ValidationError, match="strictly increasing"):
        EngineHistory(engine_id="e", readings=[_reading(2), _reading(1)])


def _settings(**kw):
    base = dict(jwt_secret_key=SecretStr("x" * 40), api_password=SecretStr("pw"), api_username="admin")
    return Settings(**{**base, **kw})


def test_authenticate_and_token():
    s = _settings()
    assert authenticate("admin", "pw", s) and not authenticate("admin", "nope", s)
    token, exp = create_access_token("admin", s)
    import jwt

    assert jwt.decode(token, "x" * 40, algorithms=["HS256"])["sub"] == "admin" and exp == 3600


def test_short_secret_is_rejected():
    with pytest.raises(AuthConfigError):
        create_access_token("admin", _settings(jwt_secret_key=SecretStr("short")))
