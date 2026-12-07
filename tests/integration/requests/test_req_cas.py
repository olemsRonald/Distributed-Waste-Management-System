"""Contract tests for Feature 30 - SPF request creation + CAS.

Role:   TEST
Branch: test/obj3/req-cas
Group:  6 - Requests (Objective 3)
Owner:  OLEME ELOBO RONALD JEAN DE DIEU (ICTU20241912) - @olemsRonald

Contract source: docs/api/requests.yaml on PR #178 (30/IMP) + ADR-0004.
Scope agreed with 30/IMP in PR #226:

  * Feature 30 exposes POST /v1/api/requests and GET /v1/api/requests/{id}.
  * Transition endpoints (assign, start, collect, cancel, reject) belong to
    Features 31, 33 and 34. They are NOT tested here.
  * The CAS surface of Feature 30 is therefore the version/ETag contract plus
    the one-active-request-per-location rule.
  * Auth is an RS256 bearer token (ADR-0001). The service takes `tenant_id`
    and `sub` only from the verified token, never from a client header.

Environment: creation validates `location_id` through the Locations HTTP API,
so these tests need that service (or its stub) reachable, otherwise the
service correctly answers 503 LOCATIONS_UNAVAILABLE.

Until 30/IMP lands `app.main`, the suite reports XFAIL; once it lands the
tests flip to XPASS and the guard in `client`/`token_factory` is removed.
"""

from __future__ import annotations

import importlib
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

pytestmark = pytest.mark.integration

BASE = "/v1/api/requests"
TENANT_A = "11111111-1111-1111-1111-111111111111"
TENANT_B = "22222222-2222-2222-2222-222222222222"
SUB_A = "citizen-a"
SUB_B = "citizen-b"
UNKNOWN_LOCATION = "00000000-0000-4000-8000-000000000000"


def _import_first(candidates: list[tuple[str, str]]):
    """Return the first importable (module, attribute) pair that is callable."""
    for module_name, attribute in candidates:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        candidate = getattr(module, attribute, None)
        if callable(candidate):
            return candidate
    return None


@pytest.fixture(scope="session")
def token_factory():
    """Signer for test bearer tokens: (sub, role, tenant_id) -> str.

    30/IMP supplies this helper in PR #178. This fixture is the single seam
    that depends on its final path; adjust the candidates when it lands.
    """
    helper = _import_first(
        [
            ("services.requests.app.auth", "issue_test_token"),
            ("services.requests.app.auth", "make_test_token"),
            ("app.auth", "issue_test_token"),
            ("app.auth", "make_test_token"),
        ]
    )
    if helper is None:
        pytest.xfail(
            "Test-token helper from 30/IMP (PR #178) is not importable yet; "
            "point token_factory at its final path."
        )
    return helper


@pytest.fixture()
def client():
    """HTTP client for the requests service, or an expected failure if absent."""
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # pragma: no cover - environment dependency
        pytest.xfail(f"fastapi/httpx not installed: {exc}")

    app = None
    for module_name in ("services.requests.app.main", "app.main"):
        try:
            app = getattr(importlib.import_module(module_name), "app")
            break
        except (ImportError, AttributeError):
            continue
    if app is None:
        pytest.xfail("Feature 30 IMP (PR #178) does not expose app.main yet.")

    with TestClient(app) as test_client:
        yield test_client


def _auth(
    token_factory,
    tenant: str = TENANT_A,
    sub: str = SUB_A,
    role: str = "citizen",
    idempotency_key: str | None = None,
) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {token_factory(sub=sub, role=role, tenant_id=tenant)}"
    }
    if idempotency_key:
        headers["X-Idempotency-Key"] = idempotency_key
    return headers


def _create(client, token_factory, location_id: str, **auth_kwargs):
    return client.post(
        BASE,
        json={"location_id": location_id},
        headers=_auth(token_factory, **auth_kwargs),
    )


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def test_create_returns_requested_state_and_version_etag(client, token_factory):
    """201 with state REQUESTED, version 1, ETag '"1"' and a Location header."""
    location = str(uuid.uuid4())

    response = _create(client, token_factory, location)

    assert response.status_code == 201, response.text
    body = response.json()
    assert uuid.UUID(body["id"])
    assert body["state"] == "REQUESTED"
    assert body["version"] == 1
    assert body["location_id"] == location
    assert body["tenant_id"] == TENANT_A
    assert body["requested_by"] == SUB_A
    assert body["priority"] == "NORMAL"
    assert response.headers["ETag"] == '"1"'
    assert response.headers["Location"].endswith(body["id"])


def test_missing_location_id_is_422(client, token_factory):
    """The only required field is location_id; omitting it is a client error."""
    response = client.post(BASE, json={}, headers=_auth(token_factory))

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "VALIDATION_ERROR"


def test_unknown_location_is_404(client, token_factory):
    """A location that does not exist in the caller's tenant is not found."""
    response = _create(client, token_factory, UNKNOWN_LOCATION)

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "LOCATION_NOT_FOUND"


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_idempotent_replay_returns_the_stored_response(client, token_factory):
    """Replaying the same X-Idempotency-Key returns the stored 201 unchanged."""
    key = str(uuid.uuid4())
    location = str(uuid.uuid4())

    first = _create(client, token_factory, location, idempotency_key=key)
    second = _create(client, token_factory, location, idempotency_key=key)

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    assert second.json() == first.json()
    assert second.headers["ETag"] == first.headers["ETag"]


def test_same_key_with_a_different_body_is_422(client, token_factory):
    """A key is bound to one body; reusing it for another body is refused."""
    key = str(uuid.uuid4())

    first = _create(client, token_factory, str(uuid.uuid4()), idempotency_key=key)
    second = _create(client, token_factory, str(uuid.uuid4()), idempotency_key=key)

    assert first.status_code == 201, first.text
    assert second.status_code == 422, second.text
    assert second.json()["code"] == "IDEMPOTENCY_KEY_REUSED"


# ---------------------------------------------------------------------------
# One active request per location (the CAS guarantee of Feature 30)
# ---------------------------------------------------------------------------


def test_second_active_request_for_same_location_is_409(client, token_factory):
    """A location may hold at most one REQUESTED/ASSIGNED/IN_PROGRESS request."""
    location = str(uuid.uuid4())

    first = _create(client, token_factory, location)
    assert first.status_code == 201, first.text

    second = _create(client, token_factory, location)

    assert second.status_code == 409, second.text
    body = second.json()
    assert body["code"] == "ACTIVE_REQUEST_EXISTS"
    assert body["existing_request_id"] == first.json()["id"]


def test_concurrent_creates_admit_exactly_one_active_request(client, token_factory):
    """Five simultaneous creates must not produce two active requests - ever."""
    location = str(uuid.uuid4())
    headers = _auth(token_factory)

    def create(_: int):
        return client.post(BASE, json={"location_id": location}, headers=headers)

    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = list(pool.map(create, range(5)))

    codes = sorted(response.status_code for response in responses)
    assert codes.count(201) == 1, f"expected exactly one winner, got {codes}"
    assert codes.count(409) == 4, f"expected four ACTIVE_REQUEST_EXISTS, got {codes}"
    assert all(
        response.json()["code"] == "ACTIVE_REQUEST_EXISTS"
        for response in responses
        if response.status_code == 409
    )


# ---------------------------------------------------------------------------
# Read + tenant isolation
# ---------------------------------------------------------------------------


def test_get_returns_etag_matching_the_version(client, token_factory):
    """Every read exposes the version that later transitions must echo in If-Match."""
    created = _create(client, token_factory, str(uuid.uuid4())).json()

    response = client.get(f"{BASE}/{created['id']}", headers=_auth(token_factory))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == created["id"]
    assert body["version"] == created["version"]
    assert response.headers["ETag"] == f'"{body["version"]}"'


def test_get_from_another_tenant_is_404(client, token_factory):
    """Ids from other tenants are not revealed: 404, never 403."""
    created = _create(client, token_factory, str(uuid.uuid4()), tenant=TENANT_A).json()

    response = client.get(
        f"{BASE}/{created['id']}",
        headers=_auth(token_factory, tenant=TENANT_B, sub=SUB_B),
    )

    assert response.status_code == 404, response.text
    assert response.json()["code"] == "REQUEST_NOT_FOUND"


def test_missing_token_is_401(client):
    """Creation requires a verified bearer token."""
    response = client.post(BASE, json={"location_id": str(uuid.uuid4())})

    assert response.status_code == 401, response.text
    assert response.json()["code"] == "UNAUTHORIZED"


def test_healthz_is_open(client):
    """Liveness is unauthenticated so the gateway can probe it."""
    response = client.get("/healthz")

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ok"}
