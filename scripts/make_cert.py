#!/usr/bin/env python3
"""Regenerate the demo TLS certificate for whatever networks this machine is on now.

    uv run python scripts/make_cert.py

`getUserMedia` only works in a secure context, and browsers exempt `localhost` and nothing
else - so the two-device call demo needs HTTPS, and the certificate has to name the address
the phone will actually type. That address changes: a phone hotspot hands out a different
subnet every time, and this project has already lost time to a certificate that named
yesterday's network.

So this enumerates the live interfaces and writes a certificate covering all of them. Run
it whenever the network changes, restart the server, and re-accept the warning on each
device. The key is throwaway and gitignored; only the config is committed.
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kavach.utils.paths import project_root

CONFIG = """[req]
distinguished_name = dn
x509_extensions = ext
prompt = no

[dn]
CN = kavach.local
O  = Kavach demo

[ext]
subjectAltName = @alt
basicConstraints = critical, CA:FALSE
keyUsage = digitalSignature, keyEncipherment
extendedKeyUsage = serverAuth

[alt]
DNS.1 = localhost
DNS.2 = kavach.local
{entries}
"""


def local_addresses() -> list[str]:
    """Every IPv4 address a second device might plausibly reach this machine on."""
    found: list[str] = []
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))
        found.append(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        probe.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if address not in found:
                found.append(address)
    except OSError:
        pass
    return [a for a in found if not a.startswith(("127.", "169.254."))]


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate the demo TLS certificate")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--extra", nargs="*", default=[],
                        help="additional IPs to cover, e.g. an address seen on the phone")
    args = parser.parse_args()

    out = Path(args.out_dir) if args.out_dir else project_root() / "certs"
    out.mkdir(parents=True, exist_ok=True)

    addresses = local_addresses()
    for extra in args.extra:
        if extra not in addresses:
            addresses.append(extra)
    if not addresses:
        raise SystemExit("no usable network address found; is anything connected?")

    entries = "\n".join(
        f"IP.{i} = {a}" for i, a in enumerate(["127.0.0.1", *addresses], start=1)
    )
    config = out / "openssl.cnf"
    config.write_text(CONFIG.format(entries=entries), encoding="utf-8")

    result = subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-days", str(args.days), "-keyout", str(out / "key.pem"),
         "-out", str(out / "cert.pem"), "-config", str(config)],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"openssl failed:\n{result.stderr[-600:]}")

    print("certificate covers:")
    for a in ["127.0.0.1", *addresses]:
        print(f"  {a}")
    print(f"\nwrote {out / 'cert.pem'}")
    print("Restart the server, then re-accept the warning once on each device.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
