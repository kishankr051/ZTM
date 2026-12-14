"""
ZTM — Phase 1: Packet Capture (Scapy)
======================================
Captures every outgoing DNS query and TCP connection attempt
to ports 80/443 on your machine.

Run as Administrator in PowerShell:
    python interceptor/packet_capture.py

Output:
    - Prints each captured event to terminal
    - Appends JSON records to logs/captured_requests.jsonl
"""

import json
import datetime
import ipaddress
import os
import sys
import threading
import requests as req_lib

try:
    from scapy.all import sniff, IP, TCP, UDP, DNS, DNSQR, DNSRR, conf
except ImportError:
    print("[ERROR] Scapy not installed. Run: pip install scapy")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "logs", "captured_requests.jsonl")
API_URL = os.getenv("ZTM_API_URL", "http://localhost:8000").rstrip("/")

# IPs to ignore — loopback, private ranges (noisy, not useful for ZTM)
IGNORE_PRIVATE = True

# Ports we care about
TARGET_PORTS = {80, 443, 8080, 8443}

# ── Helpers ───────────────────────────────────────────────────────────────────

def is_private_ip(ip_str: str) -> bool:
    """Return True if the IP is a private/loopback address."""
    try:
        return ipaddress.ip_address(ip_str).is_private
    except ValueError:
        return False


def log_record(record: dict):
    """Append a JSON record to the log file and print a summary line."""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    # Pretty terminal output
    tag = record.get("type", "?").upper()
    if tag == "DNS_QUERY":
        print(f"  [DNS]  {record['domain']}")
    elif tag == "TCP_CONNECT":
        proto = "HTTPS" if record["dst_port"] == 443 else "HTTP"
        print(f"  [{proto}] {record['src_ip']} → {record['dst_ip']}:{record['dst_port']}")


# ── Packet handlers ───────────────────────────────────────────────────────────
def score_domain_async(domain: str):
    """Send domain to ZTM API in a background thread — non-blocking."""
    def _call():
        try:
            r = req_lib.post(
                f"{API_URL}/predict",
                json={"url": f"https://{domain}", "enrich": False},
                timeout=3,
            )
            data = r.json()
            decision = data.get("decision", "?")
            score    = data.get("trust_score", 0)
            if decision in ("block_hard", "block_soft"):
                print(f"  🚫 BLOCKED [{score:5.1f}] {domain} — {data.get('reason','')}")
            elif decision == "warn":
                print(f"  ⚠️  WARN   [{score:5.1f}] {domain}")
        except Exception:
            pass  # API not running — silent fail

    threading.Thread(target=_call, daemon=True).start()

def handle_dns(packet):
    """
    Fire on every outgoing DNS query.
    A DNS query is the very first thing that happens when your
    browser tries to visit a website — it's asking 'what is the
    IP address for google.com?'

    This gives us the domain name BEFORE the TCP connection opens,
    which is the ideal moment to score it.
    """
    if not (packet.haslayer(DNS) and packet.haslayer(DNSQR)):
        return

    # Only capture outgoing queries (qr=0 means it's a question, not an answer)
    if packet[DNS].qr != 0:
        return

    domain = packet[DNSQR].qname.decode(errors="ignore").rstrip(".")

    # Skip empty or purely numeric (reverse DNS lookups)
    if not domain or domain.replace(".", "").isdigit():
        return

    record = {
        "type": "dns_query",
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "domain": domain,
        "query_type": packet[DNSQR].qtype,          # 1=A, 28=AAAA, 5=CNAME
        "src_ip": packet[IP].src if packet.haslayer(IP) else None,
    }

    log_record(record)
    score_domain_async(domain) 


def handle_tcp(packet):
    """
    Fire on every new outgoing TCP connection (SYN packet) to web ports.
    A SYN packet is the 'hello, I want to connect' message — it fires
    exactly once per new connection, before any data is sent.

    This captures raw IP-to-IP connections, useful when a process
    connects directly without a prior DNS lookup (e.g. hardcoded IPs).
    """
    if not (packet.haslayer(TCP) and packet.haslayer(IP)):
        return

    tcp = packet[TCP]
    ip  = packet[IP]

    # SYN only (flags = 0x02), destination port is a web port
    if tcp.flags != 0x02:
        return
    if tcp.dport not in TARGET_PORTS:
        return

    dst_ip = ip.dst

    # Optionally skip private/loopback IPs
    if IGNORE_PRIVATE and is_private_ip(dst_ip):
        return

    record = {
        "type": "tcp_connect",
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "src_ip": ip.src,
        "dst_ip": dst_ip,
        "dst_port": tcp.dport,
        "protocol": "https" if tcp.dport in {443, 8443} else "http",
        "ttl": ip.ttl,
    }

    log_record(record)


# ── Main dispatcher ───────────────────────────────────────────────────────────

def process_packet(packet):
    """Route each packet to the right handler."""
    if packet.haslayer(DNS):
        handle_dns(packet)
    elif packet.haslayer(TCP):
        handle_tcp(packet)


# ── Entry point ───────────────────────────────────────────────────────────────

def start_capture(interface: str = None, count: int = 0):
    """
    Start sniffing.

    Args:
        interface: network interface name (None = auto-detect best one)
        count:     number of packets to capture (0 = infinite)
    """
    print("=" * 55)
    print("  ZTM — Zero Trust Monitor  |  Phase 1: Capture")
    print("=" * 55)
    print(f"  Log file : {os.path.abspath(LOG_FILE)}")
    print(f"  API URL  : {API_URL}")
    print(f"  Filter   : DNS + TCP SYN to ports {sorted(TARGET_PORTS)}")
    print(f"  Interface: {interface or 'auto'}")
    print("  Press Ctrl+C to stop.\n")

    # BPF filter: DNS (udp port 53) OR TCP SYN to our target ports
    port_filter = " or ".join(f"tcp port {p}" for p in sorted(TARGET_PORTS))
    bpf_filter  = f"udp port 53 or ({port_filter})"

    try:
        sniff(
            iface=interface,
            filter=bpf_filter,
            prn=process_packet,
            store=False,          # don't hold packets in memory
            count=count,
        )
    except PermissionError:
        print("\n[ERROR] Permission denied — run PowerShell as Administrator.")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[ZTM] Capture stopped by user.")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("  Make sure Npcap is installed: https://npcap.com/#download")
        sys.exit(1)


if __name__ == "__main__":
    # Optional: pass interface name as first argument
    # e.g.  python packet_capture.py "Wi-Fi"
    iface = sys.argv[1] if len(sys.argv) > 1 else None
    start_capture(interface=iface)
