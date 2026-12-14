"""
ZTM — tests/test_interceptor.py
=================================
Unit tests for the packet capture logic.
These run WITHOUT needing admin rights or a real network —
we feed fake Scapy packets directly to the handler functions.

Run:
    python -m pytest interceptor/tests/test_interceptor.py -v
"""

import json
import os
import sys
import tempfile
import pytest

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from scapy.all import IP, TCP, UDP, DNS, DNSQR, Ether
import interceptor.packet_capture as cap


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def temp_log(tmp_path, monkeypatch):
    """Redirect log output to a temp file for each test."""
    log_path = str(tmp_path / "test_capture.jsonl")
    monkeypatch.setattr(cap, "LOG_FILE", log_path)
    return log_path


def read_log(log_path: str) -> list:
    """Read all JSON records from a log file."""
    if not os.path.exists(log_path):
        return []
    with open(log_path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── DNS tests ─────────────────────────────────────────────────────────────────

def make_dns_query(domain: str, src_ip: str = "192.168.1.5"):
    """Build a fake outgoing DNS query packet."""
    return (
        IP(src=src_ip, dst="8.8.8.8") /
        UDP(sport=54321, dport=53) /
        DNS(rd=1, qr=0, qd=DNSQR(qname=domain))
    )


def test_dns_query_captured(temp_log):
    """A standard DNS query should be logged with correct domain."""
    pkt = make_dns_query("example.com")
    cap.handle_dns(pkt)
    records = read_log(temp_log)

    assert len(records) == 1
    assert records[0]["type"] == "dns_query"
    assert records[0]["domain"] == "example.com"


def test_dns_suspicious_domain(temp_log):
    """A suspicious-looking domain should still be captured normally."""
    pkt = make_dns_query("paypa1-secure-login.xyz")
    cap.handle_dns(pkt)
    records = read_log(temp_log)

    assert len(records) == 1
    assert records[0]["domain"] == "paypa1-secure-login.xyz"


def test_dns_answer_ignored(temp_log):
    """DNS answer packets (qr=1) should NOT be logged — we only want queries."""
    pkt = (
        IP(src="8.8.8.8", dst="192.168.1.5") /
        UDP(sport=53, dport=54321) /
        DNS(qr=1, qd=DNSQR(qname="example.com"))   # qr=1 = answer
    )
    cap.handle_dns(pkt)
    records = read_log(temp_log)

    assert len(records) == 0, "DNS answers should not be logged"


def test_dns_empty_domain_ignored(temp_log):
    """Empty domain strings should be silently skipped."""
    pkt = make_dns_query("")
    cap.handle_dns(pkt)
    records = read_log(temp_log)

    assert len(records) == 0


def test_dns_multiple_domains(temp_log):
    """Multiple DNS queries should each produce one record."""
    domains = ["google.com", "github.com", "evil-phish.tk"]
    for d in domains:
        cap.handle_dns(make_dns_query(d))

    records = read_log(temp_log)
    assert len(records) == 3
    captured_domains = [r["domain"] for r in records]
    for d in domains:
        assert d in captured_domains


# ── TCP tests ─────────────────────────────────────────────────────────────────

def make_tcp_syn(dst_ip: str, dst_port: int, src_ip: str = "192.168.1.5"):
    """Build a fake outgoing TCP SYN packet."""
    return IP(src=src_ip, dst=dst_ip) / TCP(sport=55000, dport=dst_port, flags="S")


def test_tcp_https_captured(temp_log):
    """A TCP SYN to port 443 should be logged as HTTPS."""
    pkt = make_tcp_syn("93.184.216.34", 443)
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    assert len(records) == 1
    assert records[0]["type"] == "tcp_connect"
    assert records[0]["protocol"] == "https"
    assert records[0]["dst_port"] == 443


def test_tcp_http_captured(temp_log):
    """A TCP SYN to port 80 should be logged as HTTP."""
    pkt = make_tcp_syn("93.184.216.34", 80)
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    assert len(records) == 1
    assert records[0]["protocol"] == "http"


def test_tcp_non_syn_ignored(temp_log):
    """ACK packets (not SYN) should not be logged — only new connections."""
    pkt = IP(src="192.168.1.5", dst="1.2.3.4") / TCP(dport=443, flags="A")   # ACK
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    assert len(records) == 0, "Non-SYN packets should be ignored"


def test_tcp_non_web_port_ignored(temp_log):
    """SYN to port 22 (SSH) should be ignored — we only track web traffic."""
    pkt = make_tcp_syn("1.2.3.4", 22)
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    assert len(records) == 0


def test_tcp_private_ip_ignored(temp_log):
    """SYN to a private IP (LAN traffic) should be skipped when IGNORE_PRIVATE=True."""
    import interceptor.packet_capture as cap2
    original = cap2.IGNORE_PRIVATE
    cap2.IGNORE_PRIVATE = True

    pkt = make_tcp_syn("192.168.1.1", 443)   # private IP
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    cap2.IGNORE_PRIVATE = original
    assert len(records) == 0, "Private IPs should be ignored"


def test_tcp_public_ip_captured(temp_log):
    """SYN to a public IP should always be captured."""
    pkt = make_tcp_syn("142.250.80.46", 443)   # a Google IP
    cap.handle_tcp(pkt)
    records = read_log(temp_log)

    assert len(records) == 1
    assert records[0]["dst_ip"] == "142.250.80.46"


# ── Helper tests ──────────────────────────────────────────────────────────────

def test_is_private_ip():
    """Check private IP detection works correctly."""
    assert cap.is_private_ip("192.168.1.1") is True
    assert cap.is_private_ip("10.0.0.1") is True
    assert cap.is_private_ip("127.0.0.1") is True
    assert cap.is_private_ip("8.8.8.8") is False
    assert cap.is_private_ip("142.250.80.46") is False


def test_log_record_creates_file(tmp_path, monkeypatch):
    """log_record() should create the log file if it doesn't exist."""
    log_path = str(tmp_path / "subdir" / "new.jsonl")
    monkeypatch.setattr(cap, "LOG_FILE", log_path)

    cap.log_record({"type": "test", "value": 42})

    assert os.path.exists(log_path)
    records = read_log(log_path)
    assert records[0]["value"] == 42


# ── Timestamp test ────────────────────────────────────────────────────────────

def test_record_has_timestamp(temp_log):
    """Every logged record must have an ISO timestamp ending in Z."""
    pkt = make_dns_query("check-timestamp.com")
    cap.handle_dns(pkt)
    records = read_log(temp_log)

    assert "timestamp" in records[0]
    assert records[0]["timestamp"].endswith("Z")