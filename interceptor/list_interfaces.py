"""
ZTM — list_interfaces.py
=========================
Run this FIRST to find the correct interface name for your machine.

Usage:
    python interceptor/list_interfaces.py

Then pass the interface name to packet_capture.py:
    python interceptor/packet_capture.py "Wi-Fi"
"""

import sys

try:
    from scapy.all import get_if_list, get_if_addr, conf
    import scapy.arch.windows as win_if
except ImportError:
    print("[ERROR] Scapy not installed. Run: pip install scapy")
    sys.exit(1)


def list_interfaces():
    print("\n  Available network interfaces on this machine:")
    print("  " + "-" * 50)

    try:
        # Windows: use Scapy's interface list with friendly names
        from scapy.arch.windows import get_windows_if_list
        ifaces = get_windows_if_list()
        for i, iface in enumerate(ifaces):
            name        = iface.get("name", "?")
            description = iface.get("description", "")
            ip          = iface.get("ips", ["no IP"])[0] if iface.get("ips") else "no IP"
            mac         = iface.get("mac", "??:??:??:??:??:??")
            print(f"  [{i}] {name}")
            print(f"       Description : {description}")
            print(f"       IP          : {ip}")
            print(f"       MAC         : {mac}")
            print()
    except Exception:
        # Fallback: basic list
        for name in get_if_list():
            ip = get_if_addr(name)
            print(f"  {name:40s}  {ip}")

    print("\n  Tip: Use the 'name' value as argument to packet_capture.py")
    print("  Example: python interceptor/packet_capture.py \"Wi-Fi\"\n")


if __name__ == "__main__":
    list_interfaces()