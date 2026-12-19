"""Short-lived Android proof-of-possession challenges for the single Studio process."""

from __future__ import annotations

import base64
import binascii
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


class WaitingForApproval(Exception):
    pass


@dataclass(slots=True)
class PhoneChallenge:
    key: bytes
    expires: float
    registration: bool
    upgrade: bool
    sponsor: str | None
    approval: str | None
    approved_at: datetime | None


def parse_phone_key(encoded: str) -> bytes:
    try:
        der = base64.b64decode(encoded, validate=True)
        key = serialization.load_der_public_key(der)
    except (ValueError, UnsupportedAlgorithm, binascii.Error) as exc:
        raise ValueError("Invalid public key") from exc
    if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
        raise ValueError("Expected a P-256 key")
    return key.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )


class PhoneChallenges:
    """Lost on restart. No pending request can create a session without fresh approval."""

    def __init__(self) -> None:
        self._pending: dict[str, PhoneChallenge] = {}
        self._lock = threading.Lock()

    def start(self, key: bytes, *, register: bool, sponsor: str | None) -> dict[str, str | None]:
        with self._lock:
            now = time.monotonic()
            self._pending = {k: v for k, v in self._pending.items() if v.expires > now}
            if len(self._pending) >= 512:
                raise OverflowError
            challenge = secrets.token_hex(32)
            approval = secrets.token_hex(16) if register and sponsor is None else None
            self._pending[challenge] = PhoneChallenge(
                key,
                now + (300 if approval else 90),
                register,
                sponsor is not None,
                sponsor,
                approval,
                datetime.now(UTC) if sponsor else None,
            )
            return {"challenge": challenge, "approval": approval}

    def approve(self, approval: str, session_id: str) -> bool:
        with self._lock:
            for entry in self._pending.values():
                if entry.approval == approval and entry.expires > time.monotonic():
                    entry.sponsor = session_id
                    entry.approval = None
                    entry.approved_at = datetime.now(UTC)
                    return True
            return False

    def finish(self, challenge: str, signature: str) -> PhoneChallenge | None:
        with self._lock:
            entry = self._pending.get(challenge)
            if not entry or entry.expires <= time.monotonic():
                return None
            if entry.approval is not None:
                raise WaitingForApproval
            del self._pending[challenge]
        key = serialization.load_der_public_key(entry.key)
        assert isinstance(key, ec.EllipticCurvePublicKey)
        try:
            key.verify(
                base64.b64decode(signature, validate=True),
                b"HighlightCraft:phone:v1:" + challenge.encode("ascii"),
                ec.ECDSA(hashes.SHA256()),
            )
        except (InvalidSignature, ValueError, binascii.Error):
            return None
        return entry
