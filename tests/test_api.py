"""Tests for the TESIS-APP API server."""

import pytest

# FastAPI test client
try:
    from fastapi.testclient import TestClient
    from spp.api.server import app
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False

pytestmark = pytest.mark.skipif(not HAS_FASTAPI, reason="fastapi not installed")


@pytest.fixture
def client():
    return TestClient(app)


class TestHealthEndpoint:
    def test_root(self, client):
        r = client.get("/")
        assert r.status_code == 200
        data = r.json()
        assert data["app"] == "TESIS-APP"
        assert data["status"] == "running"
        assert "endpoints" in data

    def test_root_has_time(self, client):
        r = client.get("/")
        data = r.json()
        assert "time" in data


class TestThesisParams:
    def test_params(self, client):
        r = client.get("/thesis/params")
        assert r.status_code == 200
        data = r.json()
        t1 = data["table_1"]
        assert t1["mu"] == 0.10
        assert t1["sigma"] == 0.20
        assert t1["gamma"] == 0.50
        assert t1["alpha"] == 0.02
        assert data["tests_passing"] == 521

    def test_utilities_listed(self, client):
        r = client.get("/thesis/params")
        data = r.json()
        assert "log" in data["utilities"]
        assert "crra" in data["utilities"]
        assert "cara" in data["utilities"]


class TestODEEndpoint:
    def test_log_ode(self, client):
        r = client.get("/thesis/ode/log")
        assert r.status_code == 200
        data = r.json()
        assert data["utility"] == "log"
        # Terminal conditions must be ~0
        tc = data["terminal_conditions"]
        assert abs(tc["A(T)"]) < 1e-6
        assert abs(tc["B(T)"]) < 1e-6
        assert abs(tc["C(T)"]) < 1e-6
        assert len(data["samples"]) == 5

    def test_crra_ode(self, client):
        r = client.get("/thesis/ode/crra?gamma=0.5")
        assert r.status_code == 200
        data = r.json()
        assert data["utility"] == "crra"
        tc = data["terminal_conditions"]
        assert abs(tc["A(T)"]) < 1e-6

    def test_cara_ode(self, client):
        r = client.get("/thesis/ode/cara?alpha=0.02")
        assert r.status_code == 200
        data = r.json()
        assert data["utility"] == "cara"

    def test_invalid_utility(self, client):
        r = client.get("/thesis/ode/invalid")
        assert r.status_code == 400


class TestPriceEndpoint:
    def test_price_spy(self, client):
        r = client.get("/price/SPY?start=2024-01-01")
        # May fail if no internet, that's OK
        if r.status_code == 200:
            data = r.json()
            assert data["symbol"] == "SPY"
            assert "last_close" in data
            assert "52w_high" in data

    def test_price_nonexistent(self, client):
        r = client.get("/price/ZZZZZZZ123")
        assert r.status_code in [404, 500]


class TestEstimateEndpoint:
    def test_estimate_spy(self, client):
        r = client.get("/estimate/SPY?start=2024-01-01")
        if r.status_code == 200:
            data = r.json()
            assert "mu" in data
            assert "sigma" in data
            assert data["n_obs"] > 0


class TestPolicyEndpoint:
    def test_policy_log(self, client):
        r = client.get("/policy?symbol=SPY&utility=log&start=2024-01-01")
        if r.status_code == 200:
            data = r.json()
            assert "pi_star" in data
            assert "recommendation" in data

    def test_policy_invalid_utility(self, client):
        r = client.get("/policy?utility=xxx")
        assert r.status_code in [400, 500]
