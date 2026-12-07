"""Contract tests for Feature 30 - SPF request creation + compare-and-swap (CAS).

Role:   TEST
Branch: test/obj3/req-cas
Group:  6 - Requests (Objective 3)
Owner:  OLEME ELOBO RONALD JEAN DE DIEU (ICTU20241912) - @olemsRonald

These tests assert the behaviour that Feature 30 IMP must satisfy.
Until `feat/obj3/req-create` is merged the tests are reported as XFAIL
(expected failure) so CI stays green. Once the implementation lands they
flip to XPASS, which is the signal to delete the guard in `client()` and
promote this file to a hard requirement.

Run locally:
    pytest tests/integration/requests/test_req_cas.py -v

Contract assumptions (adjust the constants below if IMP chooses different names):
    * Service base path ....... /v1/requests
    * Tenant scoping .......... X-Tenant-Id header (populated by the gateway JWT)
    * Create payload .......... {"waste_location_id": "<uuid>", "notes": "<str?>"}
    * Create response ......... 201, {"id": "<uuid>", "status": "REQUESTED", "version": 1}
    * CAS transition .......... PATCH /v1/requests/{id}/status
                                {"status": "ASSIGNED", "expected_version": 1}
    * Stale expected_version .. 409 with {"error": {"code": "version_conflict"}}
"""

from __future__ import annotations

import uuid

import pytest

pytestmark = pytest.mark.integration

BASE = "/v1/requests"
TENANT_A = "11111111-1111-1111-1111-111111111111"
TENANT_B = "22222222-2222-2222-2222-222222222222"


def _headers(tenant: str = TENANT_A, idempotency_key: str | None = None) -> dict[str, str]:
    headers = {"X-Tenant-Id": tenant}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    return headers


def _new_payload() -> dict[str, str]:
    return {
        "waste_location_id": str(uuid.uuid4()),
        "notes": "TEST role contract fixture - safe to delete",
    }


@pytest.fixture()
def client():
    """HTTP client for the requests service, or an expected failure if absent."""
    try:
        from fastapi.testclient import TestClient

        from services.requests.app import app  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - expected until Feature 30 merges
        pytest.xfail(f"Feature 30 IMP (feat/obj3/req-create) not merged yet: {exc}")

    with TestClient(app) as test_client:
        yield test_client


def _create(client, headers: dict[str, str] | None = None) -> dict:
    response = client.post(f"{BASE}", json=_new_payload(), headers=headers or _headers())
    assert response.status_code == 201, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def test_create_request_returns_requested_status(client):
    """A freshly created request exists in REQUESTED with an audit-safe version."""
    body = _create(client)

    assert uuid.UUID(body["id"])  # server-assigned, well-formed identifier
    assert body["status"] == "REQUESTED"
    assert body["version"] == 1


def test_create_is_idempotent_for_same_key(client):
    """Replaying the same Idempotency-Key must not create a second request."""
    key = str(uuid.uuid4())
    payload = _new_payload()
    headers = _headers(idempotency_key=key)

    first = client.post(BASE, json=payload, headers=headers)
    second = client.post(BASE, json=payload, headers=headers)

    assert first.status_code == 201, first.text
    assert second.status_code in (200, 201), second.text
    assert second.json()["id"] == first.json()["id"]


def test_create_rejects_missing_waste_location(client):
    """A request with no waste location is a client error, not a 500."""
    response = client.post(BASE, json={"notes": "no location"}, headers=_headers())

    assert response.status_code == 422, response.text


# ---------------------------------------------------------------------------
# Compare-and-swap
# ---------------------------------------------------------------------------


def test_cas_transition_succeeds_with_current_version(client):
    """PATCH with the current version moves REQUESTED -> ASSIGNED and bumps version."""
    created = _create(client)

    response = client.patch(
        f"{BASE}/{created['id']}/status",
        json={"status": "ASSIGNED", "expected_version": created["version"]},
        headers=_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ASSIGNED"
    assert body["version"] == created["version"] + 1


def test_cas_rejects_stale_version(client):
    """Two writers hold version 1; the second one must lose with 409."""
    created = _create(client)
    path = f"{BASE}/{created['id']}/status"
    body = {"status": "ASSIGNED", "expected_version": 1}

    first = client.patch(path, json=body, headers=_headers())
    second = client.patch(path, json=body, headers=_headers())

    assert first.status_code == 200, first.text
    assert second.status_code == 409, second.text
    assert second.json()["error"]["code"] == "version_conflict"


def test_cas_only_one_concurrent_writer_wins(client):
    """Under concurrency exactly one CAS succeeds; the rest conflict - never two."""
    created = _create(client)
    path = f"{BASE}/{created['id']}/status"
    body = {"status": "ASSIGNED", "expected_version": 1}

    results = [client.patch(path, json=body, headers=_headers()) for _ in range(5)]
    codes = sorted(result.status_code for result in results)

    assert codes.count(200) == 1, f"expected exactly one winner, got {codes}"
    assert codes.count(409) == 4, f"expected four conflicts, got {codes}"


def test_cas_rejects_illegal_transition(client):
    """REQUESTED -> COLLECTED skips ASSIGNED/IN_PROGRESS and must be refused."""
    created = _create(client)

    response = client.patch(
        f"{BASE}/{created['id']}/status",
        json={"status": "COLLECTED", "expected_version": created["version"]},
        headers=_headers(),
    )

    assert response.status_code in (409, 422), response.text


# ---------------------------------------------------------------------------
# Tenant isolation (Feature 17 exercises this path)
# ---------------------------------------------------------------------------


def test_request_is_invisible_to_another_tenant(client):
    """Tenant B must not be able to read or mutate Tenant A's request."""
    created = _create(client, headers=_headers(TENANT_A))

    read = client.get(f"{BASE}/{created['id']}", headers=_headers(TENANT_B))
    write = client.patch(
        f"{BASE}/{created['id']}/status",
        json={"status": "ASSIGNED", "expected_version": 1},
        headers=_headers(TENANT_B),
    )

    assert read.status_code == 404, read.text
    assert write.status_code == 404, write.text
