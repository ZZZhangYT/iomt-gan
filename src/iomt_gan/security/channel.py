"""AES-256-GCM packet layer, per-record neural keys and replay protection."""
from __future__ import annotations

import struct

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

HEADER = struct.Struct(">HQ")   # device id (2 bytes), record counter (8 bytes)
TAG_BYTES = 16


def _hkdf(master: bytes, info: bytes, length: int) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=None, info=info).derive(master)


class SecureChannel:
    """Separate keys are derived for AES and for the neural layer.

    The 96-bit nonce is built from the device id and a counter. A counter must never be
    reused with one master key, so a real deployment has to persist it across restarts.
    """

    def __init__(self, master_key: bytes, device_id: int = 1):
        if len(master_key) != 32:
            raise ValueError("master_key must be 32 bytes")
        self.master_key = master_key
        self.device_id = device_id
        self._aead = AESGCM(_hkdf(master_key, b"iomt-aes-256-gcm", 32))

    def neural_key(self, counter: int, bits: int) -> np.ndarray:
        info = b"iomt-neural-key" + HEADER.pack(self.device_id, counter)
        raw = _hkdf(self.master_key, info, (bits + 7) // 8)
        return np.unpackbits(np.frombuffer(raw, np.uint8))[:bits].astype(np.float32) * 2.0 - 1.0

    def _nonce(self, device_id: int, counter: int) -> bytes:
        return struct.pack(">HHQ", 0, device_id, counter)

    def seal(self, payload: bytes, counter: int) -> bytes:
        header = HEADER.pack(self.device_id, counter)
        return header + self._aead.encrypt(self._nonce(self.device_id, counter), payload, header)

    def open(self, packet: bytes) -> tuple[int, bytes]:
        """Return (counter, payload). Raises InvalidTag if the packet was changed."""
        header, body = packet[: HEADER.size], packet[HEADER.size :]
        device_id, counter = HEADER.unpack(header)
        return counter, self._aead.decrypt(self._nonce(device_id, counter), body, header)


class ReplayGuard:
    """Accept only counters above the highest authenticated counter."""

    def __init__(self):
        self.last = -1

    def accept(self, counter: int) -> bool:
        if counter <= self.last:
            return False
        self.last = counter
        return True
