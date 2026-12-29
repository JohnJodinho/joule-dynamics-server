"""Phase 2 Workstream 1 alert-correctness tests (findings F1, F3, G2, G4, S3).

All calls mocked: no Supabase, Resend, Groq or network calls happen here.
The dummy env values are exported by the test run, not by this file, so
importing the service picks them up. DISABLE_DB_LOGGING=1 is set by the
test run, so setup_logger never attempts a Supabase write.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import routes.v1.alerts as alert_routes
import services.alert_service as svc
import workers.alert_evaluator as ev


def run(coro):
    return asyncio.run(coro)


# --- Fakes (same shape as tests/test_alerts_phase5.py) -----------------------


class FakeTable:
    def __init__(self, client):
        self.client = client
        self._fail_update_with = None

    def select(self, *_a, **_k):
        return self

    def eq(self, *_a, **_k):
        return self

    def in_(self, *_a, **_k):
        return self

    def insert(self, row):
        self.client.inserted.append(row)
        return self

    def update(self, fields):
        self.client.updates.append(fields)
        return self

    def delete(self):
        self.client.deleted += 1
        return self

    def execute(self):
        if self.client.fail_update_with is not None and self.client.updates:
            raise self.client.fail_update_with
        result = MagicMock()
        result.data = self.client.rows
        result.count = self.client.count
        return result


class FakeClient:
    def __init__(self, rows=None, count=0, fail_update_with=None):
        self.rows = rows or []
        self.count = count
        self.inserted = []
        self.updates = []
        self.deleted = 0
        self.fail_update_with = fail_update_with
        self._table = FakeTable(self)

    def table(self, _name):
        return self._table


def make_pending_row(**overrides):
    row = {
        "id": "s1",
        "email": "user@example.com",
        "criteria_type": "spike",
        "criteria": {"market": "Lagos"},
        "unsubscribe_token": "unsub-token",
        "confirmation_token": "confirm-token",
        "status": "pending",
        "created_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
    }
    row.update(overrides)
    return row


def _create(client, count=0, snapshot=None, **kwargs):
    args = {"email": "user@example.com", "criteria_type": "spike",
            "criteria": {"market": "Lagos"}, "raw_text": "alert me"}
    args.update(kwargs)
    with patch.object(svc, "_service_client", client), \
            patch.object(svc, "_count_active_subscriptions",
                         new=AsyncMock(return_value=count)), \
            patch.object(svc, "send_confirmation_email",
                         new=AsyncMock(return_value=True)), \
            patch.object(svc, "execute_tool_rpc",
                         new=AsyncMock(return_value=snapshot)):
        return run(svc.create_pending_subscription(**args))


class TestUnsubscribeFix:
    """1.1 (F1): unsubscribe sets status only, and the second click
    reaches the already-unsubscribed branch."""

    def _unsub(self, client, token="unsub-token"):
        with patch.object(svc, "_service_client", client):
            return run(svc.unsubscribe(token))

    def test_unsubscribe_success_sets_status_only(self):
        row = make_pending_row(status="active")
        client = FakeClient(rows=[row])
        result = self._unsub(client)
        assert result["status"] == "unsubscribed"
        assert client.updates == [{"status": "unsubscribed"}]
        assert all("unsubscribe_token" not in u for u in client.updates)

    def test_double_unsubscribe_reaches_already_branch(self):
        row = make_pending_row(status="unsubscribed")
        client = FakeClient(rows=[row])
        result = self._unsub(client)
        assert result["status"] == "already_unsubscribed"
        assert client.updates == []

    def test_bogus_token_is_error(self):
        client = FakeClient(rows=[])
        result = self._unsub(client, token="bogus-token")
        assert result["status"] == "error"
        assert client.updates == []

    def test_unsubscribe_route_pages(self):
        active = FakeClient(rows=[make_pending_row(status="active")])
        with patch.object(svc, "_service_client", active):
            resp = run(alert_routes.unsubscribe_alert("unsub-token"))
        assert resp.status_code == 200
        assert "Unsubscribed" in resp.body.decode()

        gone = FakeClient(rows=[make_pending_row(status="unsubscribed")])
        with patch.object(svc, "_service_client", gone):
            resp = run(alert_routes.unsubscribe_alert("unsub-token"))
        assert resp.status_code == 200
        assert "Already Unsubscribed" in resp.body.decode()

        none = FakeClient(rows=[])
        with patch.object(svc, "_service_client", none):
            resp = run(alert_routes.unsubscribe_alert("bogus-token"))
        assert resp.status_code == 400
        assert "Unsubscribe Failed" in resp.body.decode()


class TestUnsubscribeLogging:
    """1.2 (F3): a failing unsubscribe logs id and code, never a token."""

    def test_failing_unsubscribe_log_has_no_token(self):
        secret = "live-token-value-must-not-appear"
        row = make_pending_row(status="active", unsubscribe_token=secret,
                               confirmation_token=secret)
        exc = Exception(
            'null value in column "unsubscribe_token" violates not-null '
            f"constraint code 23502 row={secret}"
        )
        client = FakeClient(rows=[row], fail_update_with=exc)

        captured = []

        class Capture(logging.Handler):
            def emit(self, record):
                captured.append(self.format(record))

        handler = Capture()
        svc.logger.addHandler(handler)
        try:
            with patch.object(svc, "_service_client", client):
                result = run(svc.unsubscribe("unsub-token"))
        finally:
            svc.logger.removeHandler(handler)

        assert result["status"] == "error"
        text = "\n".join(captured)
        assert secret not in text
        assert "s1" in text
        assert "23502" in text


class TestConfirmationReissue:
    """1.3 (G2): expired and invalid are distinct, and the expired link
    can be resent to a fresh confirmation."""

    def _confirm(self, client, token="confirm-token"):
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_subscription_active_email",
                             new=AsyncMock(return_value=True)):
            return run(svc.confirm_subscription(token))

    def test_expired_and_invalid_messages_differ(self):
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        expired = self._confirm(
            FakeClient(rows=[make_pending_row(created_at=old)]))
        invalid = self._confirm(FakeClient(rows=[]))
        assert expired["status"] == "expired"
        assert invalid["status"] == "error"
        assert expired["message"] != invalid["message"]
        assert "expired" in expired["message"]
        assert "expired" not in invalid["message"]
        assert "not valid" in invalid["message"]

    def test_expired_row_is_kept(self):
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        client = FakeClient(rows=[make_pending_row(created_at=old)])
        result = self._confirm(client)
        assert result["status"] == "expired"
        assert client.deleted == 0

    def test_expired_page_offers_one_tap_resend(self):
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        client = FakeClient(rows=[make_pending_row(created_at=old)])
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_subscription_active_email",
                             new=AsyncMock(return_value=True)):
            resp = run(alert_routes.confirm_alert("confirm-token"))
        assert resp.status_code == 400
        body = resp.body.decode()
        assert "This Link Has Expired" in body
        assert "Send a fresh confirmation email" in body
        assert 'action="/api/v1/alerts/resend-confirmation"' in body
        assert "confirm-token" in body

    def test_invalid_page_has_no_resend_form(self):
        client = FakeClient(rows=[])
        with patch.object(svc, "_service_client", client):
            resp = run(alert_routes.confirm_alert("bogus-token"))
        assert resp.status_code == 400
        body = resp.body.decode()
        assert "Confirmation Failed" in body
        assert "resend-confirmation" not in body
        assert "not valid" in body

    def test_resend_refreshes_token_and_sends_fresh_mail(self):
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        client = FakeClient(rows=[make_pending_row(created_at=old)])
        sent = {}

        async def fake_send(to, token, summary):
            sent["to"] = to
            sent["token"] = token
            return True

        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_confirmation_email", side_effect=fake_send):
            result = run(svc.resend_confirmation(token="confirm-token"))
        assert result["status"] == "pending"
        assert sent["to"] == "user@example.com"
        assert sent["token"] != "confirm-token"
        assert client.updates == [{
            "confirmation_token": sent["token"],
            "created_at": client.updates[0]["created_at"],
        }]
        assert client.updates[0]["created_at"] > old

    def test_resend_then_fresh_link_confirms(self):
        """End to end in miniature: expire, resend, confirm the fresh link."""
        old = (datetime.now(timezone.utc) - timedelta(hours=49)).isoformat()
        client = FakeClient(rows=[make_pending_row(created_at=old)])
        sent = {}

        async def fake_send(to, token, summary):
            sent["token"] = token
            return True

        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_confirmation_email", side_effect=fake_send):
            resent = run(svc.resend_confirmation(token="confirm-token"))
        assert resent["status"] == "pending"

        fresh_row = make_pending_row(
            confirmation_token=sent["token"],
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        fresh_client = FakeClient(rows=[fresh_row])
        with patch.object(svc, "_service_client", fresh_client), \
                patch.object(svc, "send_subscription_active_email",
                             new=AsyncMock(return_value=True)):
            confirmed = run(svc.confirm_subscription(sent["token"]))
        assert confirmed["status"] == "active"
        assert fresh_client.updates[0]["status"] == "active"

    def test_resend_with_no_pending_row_is_error(self):
        client = FakeClient(rows=[])
        with patch.object(svc, "_service_client", client):
            result = run(svc.resend_confirmation(token="bogus-token"))
        assert result["status"] == "error"
        assert "subscribe again" in result["message"]

    def test_resend_route_renders_success_page(self):
        client = FakeClient(rows=[make_pending_row()])
        with patch.object(svc, "_service_client", client), \
                patch.object(svc, "send_confirmation_email",
                             new=AsyncMock(return_value=True)):
            resp = run(alert_routes.resend_confirmation_link(token="confirm-token"))
        assert resp.status_code == 200
        assert "Check Your Inbox" in resp.body.decode()


class TestDuplicateSubscriptions:
    """1.4 (G4): a second identical subscription is blocked, naming the
    existing alert, and creates no row."""

    def test_identical_second_subscribe_is_blocked(self):
        existing = make_pending_row(status="active")
        client = FakeClient(rows=[existing])
        result = _create(client)
        assert result["status"] == "duplicate"
        assert result["status_code"] == 409
        assert "already have this alert" in result["message"]
        assert "Price spike" in result["message"]
        assert "Lagos" in result["message"]
        assert client.inserted == []

    def test_pending_duplicate_is_blocked_too(self):
        existing = make_pending_row(status="pending")
        client = FakeClient(rows=[existing])
        result = _create(client)
        assert result["status"] == "duplicate"
        assert "pending confirmation" in result["message"]
        assert client.inserted == []

    def test_different_criteria_is_allowed(self):
        existing = make_pending_row(
            criteria={"market": "Abuja"})
        client = FakeClient(rows=[existing])
        result = _create(client)
        assert result["status"] == "pending"
        assert len(client.inserted) == 1


class TestPropertyValidation:
    """1.5 (S3): a property search that matches nothing is rejected at
    subscribe time, and the evaluator flags it."""

    def test_nonsense_property_rejected_naming_no_match(self):
        client = FakeClient()
        result = _create(
            client,
            criteria_type="price_threshold",
            criteria={"property_search": "Nonsense Towers XYZ",
                      "operator": "below", "value": 100},
            snapshot={"status": "success", "data": []},
        )
        assert result["status_code"] == 400
        assert "Nonsense Towers XYZ" in result["message"]
        assert "No property matching" in result["message"]
        assert client.inserted == []

    def test_known_property_is_accepted(self):
        client = FakeClient()
        result = _create(
            client,
            criteria_type="price_threshold",
            criteria={"property_search": "Nirvana apartments",
                      "operator": "below", "value": 100},
            snapshot={"status": "success",
                      "property_name": "Nirvana apartments"},
        )
        assert result["status"] == "pending"
        assert len(client.inserted) == 1

    def test_lookup_failure_fails_closed(self):
        client = FakeClient()
        result = _create(
            client,
            criteria_type="availability_change",
            criteria={"property_search": "Nirvana apartments",
                      "watch_for": "available"},
            snapshot={"status": "error", "message": "db down"},
        )
        assert result["status_code"] == 503
        assert client.inserted == []

    def test_evaluator_marks_no_match_needs_attention(self):
        sub = {
            "id": "sub-1", "email": "user@example.com",
            "criteria_type": "price_threshold",
            "criteria": {"property_search": "Nonsense Towers XYZ",
                         "operator": "below", "value": 100},
            "unsubscribe_token": "unsub", "last_fired_at": None,
            "last_fired_value": None, "needs_attention": False,
        }
        client = FakeClient()
        with patch.object(ev, "execute_tool_rpc",
                          new=AsyncMock(return_value={"status": "success", "data": []})), \
                patch.object(ev, "_get_service_client", return_value=client):
            fired = run(ev._evaluate_subscription(sub))
        assert not fired
        assert client.updates == [{"needs_attention": True}]

    def test_evaluator_proceeds_when_property_matches(self):
        sub = {
            "id": "sub-1", "email": "user@example.com",
            "criteria_type": "price_threshold",
            "criteria": {"property_search": "Nirvana apartments",
                         "operator": "below", "value": 100},
            "unsubscribe_token": "unsub", "last_fired_at": None,
            "last_fired_value": None, "needs_attention": False,
        }
        snap = {"status": "success", "property_name": "Nirvana apartments",
                "current_rate": 80, "is_available": False}
        client = FakeClient()
        with patch.object(ev, "execute_tool_rpc",
                          new=AsyncMock(return_value=snap)), \
                patch.object(ev, "send_alert_email",
                             new=AsyncMock(return_value=True)), \
                patch.object(ev, "_get_service_client", return_value=client):
            fired = run(ev._evaluate_subscription(sub))
        assert fired
        assert client.updates[-1]["last_fired_value"] == 80.0
        assert all(u.get("needs_attention") is not True for u in client.updates)


class TestWs1Artifacts:
    def test_duplicate_index_migration_exists_and_is_pending(self):
        from pathlib import Path
        sql = (Path(__file__).parent.parent / "misc"
               / "phase2_ws1_duplicate_alert_index.sql").read_text()
        assert "PENDING AUTHORISATION" in sql
        assert "idx_alert_subs_no_duplicates" in sql
        assert "WHERE status IN ('active', 'pending')" in sql
