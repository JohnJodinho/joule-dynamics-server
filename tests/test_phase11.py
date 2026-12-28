"""Stage 2 Phase 11 tests: retirement and data (RET-01, BE-11, DAT-04,
DAT-08).

All calls mocked: no LLM, Supabase, embedding service or network calls
happen here. The dummy env values are exported by the test run (see the
Phase 11 run log), not by this file, so importing the modules picks them
up. DISABLE_DB_LOGGING=1 is set by the test run, so setup_logger never
attempts a Supabase write. CONTACT_EMAIL is set by the test run, so the
BE-11 startup check passes on import; the unset case is tested in a
subprocess. The SQL migrations (DAT-05 view, DAT-06 dedup view, RET-01
KPI rewrite, DAT-09 indexes, DAT-10 deny policy) are validated against a
local Postgres with synthetic data by /tmp/validate_phase11_sql.py, not
here, because the test venv has no pgserver dependency.
"""

import os
import subprocess
import sys

import pytest

import config
import services.supabase_service as ss


def test_rate_window_days_table():
    """DAT-08: the window table holds the agreed values."""
    assert config.RATE_WINDOW_DAYS == {
        "trend": 14,
        "anomaly": 30,
        "spike": 7,
        "volatile": 14,
        "rate_changes": 7,
    }


@pytest.mark.parametrize(
    ("normalizer", "key", "expected"),
    [
        (ss._norm_market_trend, "p_days", 14),
        (ss._norm_spike_alerts, "days_param", 7),
        (ss._norm_rate_anomaly_report, "p_days", 30),
        (ss._norm_most_volatile_properties, "p_days", 14),
        (ss._norm_property_rate_changes, "days_param", 7),
        (ss._norm_market_rate_changes, "p_days", 7),
    ],
)
def test_normalizer_defaults_come_from_window_table(normalizer, key, expected):
    """DAT-08: every normalizer default reads from RATE_WINDOW_DAYS."""
    args = {"p_market": "Lagos", "p_property_search": "x"}
    out = normalizer(args)
    assert out[key] == expected


def test_normalizer_explicit_days_still_win():
    """DAT-08: a caller-supplied window is honoured, not overridden."""
    out = ss._norm_property_rate_changes(
        {"p_property_search": "x", "days_param": 21})
    assert out["days_param"] == 21


def test_contact_defaults_are_not_placeholders():
    """BE-11: the old placeholder contacts are gone. CONTACT_EMAIL comes
    from the test run env; CONTACT_WHATSAPP is unset there, so it shows
    the code default, which must be empty."""
    assert config.CONTACT_EMAIL != "hello@example.com"
    assert config.CONTACT_WHATSAPP == ""


def test_startup_fails_without_contact_email():
    """BE-11: importing config with CONTACT_EMAIL unset raises."""
    env = dict(os.environ)
    env.pop("CONTACT_EMAIL", None)
    env["SUPABASE_URL"] = "https://example.supabase.co"
    env["SUPABASE_SERVICE_ROLE_KEY"] = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ4In0.sig"
    env["SUPABASE_ANON_KEY"] = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ4In0.sig"
    env["GROQ_API_KEY"] = "x"
    env["EMBEDDING_API_URL"] = "https://example.invalid"
    env["EMBEDDING_API_KEY"] = "x"
    env["DISABLE_DB_LOGGING"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", "import config"],
        env=env, capture_output=True, text=True, cwd=os.getcwd(),
        timeout=60,
    )
    assert proc.returncode != 0
    assert "CONTACT_EMAIL is not set" in proc.stderr


def test_subscription_email_has_no_sample_preview(monkeypatch):
    """BE-11: the subscription confirmation email carries no sample alert
    preview and no dead '#' links."""
    import asyncio

    import services.email_service as es

    sent = {}

    class _FakeSMTP:
        def __init__(self, *a, **k):
            pass

        def starttls(self):
            pass

        def login(self, *a, **k):
            pass

        def sendmail(self, from_addr, to_addrs, msg):
            sent["msg"] = msg

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(es.smtplib, "SMTP", _FakeSMTP)

    ok = asyncio.run(es.send_subscription_active_email(
        "user@example.com", "spike",
        {"market": "Lagos", "days": 7}, "tok-123"))
    assert ok is True
    # The MIME body is base64 encoded (the subject carries a non-ASCII
    # check mark), so decode the part before asserting on its text.
    from email import policy
    from email.parser import Parser
    parsed = Parser(policy=policy.default).parsestr(sent["msg"])
    body = parsed.get_body(preferencelist=("html",)).get_content()
    assert "Sample alert preview" not in body
    assert 'href="#"' not in body
    assert "unsubscribe?token=tok-123" in body
