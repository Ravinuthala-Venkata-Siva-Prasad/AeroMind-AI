from fastapi.testclient import TestClient
from aeromind.api.main import app

client = TestClient(app)


def test_root_redirects_to_frontend():
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (307, 308)
    assert response.headers["location"] == "/app/"


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_info_endpoint():
    response = client.get("/api/info")
    assert response.status_code == 200
    assert "Hybrid RAG" in response.json()["modules"]


def test_frontend_is_served():
    response = client.get("/app/")
    assert response.status_code == 200
    assert "AeroMind AI" in response.text
