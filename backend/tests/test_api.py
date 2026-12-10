import os
import tempfile

# Use an isolated SQLite database for standalone API tests
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp_db.name}"
os.environ["GEMINI_API_KEY"] = ""
os.environ["SMTP_HOST"] = ""

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402
from app.routers import auth as auth_router  # noqa: E402


def test_full_smart_gate_flow(monkeypatch):
    sent_emails = []

    def fake_send_two_factor_email(to_email: str, full_name: str, code: str, expire_minutes: int) -> str:
        sent_emails.append({"to_email": to_email, "full_name": full_name, "code": code})
        return "smtp"

    monkeypatch.setattr(auth_router, "send_two_factor_email", fake_send_two_factor_email)

    with TestClient(app) as client:
        # 1. Health check
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # 2. Register homeowner
        r = client.post(
            "/api/auth/register",
            json={
                "full_name": "Almas Owner",
                "house_name": "Almaty House",
                "email": "almas@example.com",
                "password": "password123",
            },
        )
        assert r.status_code == 201
        token = r.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 3. Register Kazakhstan car plate
        r = client.post(
            "/api/plates",
            headers=headers,
            json={
                "plate_number": "123abc02",
                "vehicle_label": "White Toyota Camry",
                "owner_name": "Almas",
            },
        )
        assert r.status_code == 201
        plate = r.json()
        assert plate["plate_number"] == "123 ABC 02"
        assert plate["region_name"] == "Almaty"

        # Reject invalid KZ plate
        r = client.post(
            "/api/plates",
            headers=headers,
            json={"plate_number": "INVALID99"},
        )
        assert r.status_code == 422

        # 4. Open gate via admin button
        r = client.post("/api/gate/open", headers=headers, json={"plate_id": plate["id"]})
        assert r.status_code == 200
        assert r.json()["decision"] == "opened"
        assert r.json()["plate_number"] == "123 ABC 02"

        # 5. Add a family member & verify login requires email 2FA
        r = client.post(
            "/api/family",
            headers=headers,
            json={
                "full_name": "Aigerim Family",
                "email": "aigerim@example.com",
                "password": "password123",
            },
        )
        assert r.status_code == 201

        r = client.post(
            "/api/auth/login",
            json={"email": "aigerim@example.com", "password": "password123"},
        )
        assert r.status_code == 200
        login_data = r.json()
        assert login_data["requires_2fa"] is True
        assert "access_token" not in login_data
        challenge_token = login_data["challenge_token"]
        assert len(sent_emails) == 1
        assert sent_emails[0]["to_email"] == "aigerim@example.com"
        first_code = sent_emails[0]["code"]
        assert len(first_code) == 6 and first_code.isdigit()

        # Wrong code is rejected
        wrong_code = "000000" if first_code != "000000" else "999999"
        r = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_token": challenge_token, "code": wrong_code},
        )
        assert r.status_code == 401

        # Resend code issues a fresh challenge & code
        r = client.post(
            "/api/auth/resend-2fa",
            json={"challenge_token": challenge_token},
        )
        assert r.status_code == 200
        new_challenge_token = r.json()["challenge_token"]
        assert len(sent_emails) == 2
        second_code = sent_emails[1]["code"]

        # Old challenge token is invalidated after resend
        r = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_token": challenge_token, "code": first_code},
        )
        assert r.status_code == 401

        # Valid code completes login and issues access token
        r = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_token": new_challenge_token, "code": second_code},
        )
        assert r.status_code == 200
        fam_headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

        # Re-using the same 2FA challenge is rejected
        r = client.post(
            "/api/auth/verify-2fa",
            json={"challenge_token": new_challenge_token, "code": second_code},
        )
        assert r.status_code == 401

        # Family member can see the same access logs
        r = client.get("/api/logs", headers=fam_headers)
        assert r.status_code == 200
        assert len(r.json()) == 1
        assert r.json()[0]["actor_name"] == "Almas Owner"

        # Disable 2FA for family member -> login succeeds directly without 2FA
        r = client.patch("/api/auth/2fa", headers=fam_headers, json={"enabled": False})
        assert r.status_code == 200
        assert r.json()["two_factor_enabled"] is False

        r = client.post(
            "/api/auth/login",
            json={"email": "aigerim@example.com", "password": "password123"},
        )
        assert r.status_code == 200
        assert r.json()["requires_2fa"] is False
        assert "access_token" in r.json()
        assert len(sent_emails) == 2  # No extra email sent

        # Re-enable 2FA for family member -> login requires 2FA again
        r = client.patch("/api/auth/2fa", headers=fam_headers, json={"enabled": True})
        assert r.status_code == 200
        assert r.json()["two_factor_enabled"] is True

        # Global TWO_FACTOR_ENABLED=False bypasses 2FA even when user.two_factor_enabled is True
        monkeypatch.setattr(auth_router.settings, "TWO_FACTOR_ENABLED", False)
        r = client.post(
            "/api/auth/login",
            json={"email": "aigerim@example.com", "password": "password123"},
        )
        assert r.status_code == 200
        assert r.json()["requires_2fa"] is False
        assert "access_token" in r.json()
        monkeypatch.setattr(auth_router.settings, "TWO_FACTOR_ENABLED", True)

        # 6. Future CV integration endpoint
        r = client.post(
            "/api/gate/cv-event",
            json={"plate_number": "123 ABC 02", "confidence": 0.95},
        )
        assert r.status_code == 200
        assert r.json()["access_granted"] is True
        assert r.json()["relay_signal"] == 1

        r = client.post(
            "/api/gate/cv-event",
            json={"plate_number": "777 XYZ 01", "confidence": 0.88},
        )
        assert r.status_code == 200
        assert r.json()["access_granted"] is False
        assert r.json()["relay_signal"] == 0

        # 7. AI Helper endpoint (fallback mode without GEMINI_API_KEY)
        r = client.post(
            "/api/assistant/chat",
            headers=headers,
            json={"message": "How do I add a Kazakhstan car plate?", "current_page": "/"},
        )
        assert r.status_code == 200
        assert r.json()["suggested_route"] == "/plates"


def test_cv_image_endpoint_stateless(monkeypatch):
    import json as json_mod
    from app.routers import gate as gate_router

    captured = {}

    class FakeResponse:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, timeout=None):
            captured["timeout"] = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, files=None, data=None):
            captured["url"] = url
            captured["files"] = files
            captured["data"] = data
            whitelist = json_mod.loads(data["whitelist"])
            is_allowed = any(item["plate"] == "123 ABC 02" for item in whitelist)
            if is_allowed:
                return FakeResponse({
                    "success": True,
                    "access_granted": True,
                    "status": "ACCESS_GRANTED",
                    "relay_signal": 1,
                    "plate": "123 ABC 02",
                    "region_name": "Almaty",
                    "format_type": "standard_2012",
                    "vehicle_label": "White Toyota Camry",
                    "owner": "Almas",
                    "confidence": 0.96,
                    "processing_time_ms": 120.0,
                })
            return FakeResponse({
                "success": True,
                "access_granted": False,
                "status": "ACCESS_DENIED",
                "relay_signal": 0,
                "plate": "999 ZZZ 01",
                "region_name": "Astana",
                "confidence": 0.91,
                "processing_time_ms": 115.0,
            })

    monkeypatch.setattr(gate_router.httpx, "AsyncClient", FakeAsyncClient)

    with TestClient(app) as client:
        r = client.post(
            "/api/auth/register",
            json={
                "full_name": "Test User",
                "house_name": "Test House",
                "email": "testcv@example.com",
                "password": "password123",
            },
        )
        assert r.status_code == 201
        headers = {"Authorization": f"Bearer {r.json()['access_token']}"}

        # Register 123 ABC 02
        r = client.post(
            "/api/plates",
            headers=headers,
            json={"plate_number": "123abc02", "vehicle_label": "White Toyota Camry"},
        )
        assert r.status_code == 201

        logs_before = client.get("/api/logs", headers=headers).json()

        # Upload a test image -> should be granted and NOT create an access log
        r = client.post(
            "/api/gate/test-image",
            headers=headers,
            files={"file": ("car.jpg", b"fake-jpeg-bytes", "image/jpeg")},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["access_granted"] is True
        assert body["plate_detected"] == "123 ABC 02"
        assert "Access is given!" in body["message"]

        logs_after = client.get("/api/logs", headers=headers).json()
        assert len(logs_after) == len(logs_before)

        # Reject non-image uploads
        r = client.post(
            "/api/gate/test-image",
            headers=headers,
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r.status_code == 400
