"""Stable hashes and seeds."""
import hashlib
import json


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def public_seed(domain, *keys):
    return int.from_bytes(hashlib.sha256(canonical([domain, *keys])).digest()[:8], "little") % (2**63 - 1)
