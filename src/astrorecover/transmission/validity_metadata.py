"""Versioned bit-packed validity-mask side-channel packets.

The packet binds a binary validity mask to an observation/patch identifier,
records its shape, and protects the payload with CRC32. CRC32 detects accidental
corruption; it is not an authentication mechanism. A real network deployment
must additionally authenticate the sender and protect the channel.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
import zlib

import numpy as np

_MAGIC = b"ARVM"
_VERSION = 1
_BITORDER_LITTLE = 0
# magic, version, bitorder, height, width, image-id length, payload length, CRC32
_HEADER = struct.Struct(">4sBBIIHII")


def _as_binary_mask(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("validity mask must be a non-empty 2D array")
    if array.dtype != np.bool_:
        try:
            finite = np.isfinite(array).all()
        except TypeError as exc:
            raise ValueError("validity mask must contain only 0/1 values") from exc
        if not finite or not np.isin(array, (0, 1)).all():
            raise ValueError("validity mask must contain only 0/1 values")
    return np.ascontiguousarray(array, dtype=np.bool_)


def serialize_validity_mask(mask: np.ndarray, *, image_id: str) -> bytes:
    """Serialize a 2D binary mask into a self-identifying bit-packed packet."""
    valid = _as_binary_mask(mask)
    if not isinstance(image_id, str) or not image_id.strip():
        raise ValueError("image_id must be a non-empty string")

    identifier = image_id.encode("utf-8")
    if len(identifier) > 65535:
        raise ValueError("UTF-8 image_id is too long for the packet header")

    height, width = map(int, valid.shape)
    if height > 0xFFFFFFFF or width > 0xFFFFFFFF:
        raise ValueError("mask dimensions exceed protocol limits")

    payload = np.packbits(
        valid.reshape(-1),
        bitorder="little",
    ).tobytes()
    # Protect the dimensions and observation identity as well as the bit data.
    header_without_checksum = _HEADER.pack(
        _MAGIC,
        _VERSION,
        _BITORDER_LITTLE,
        height,
        width,
        len(identifier),
        len(payload),
        0,
    )
    checksum = zlib.crc32(
        header_without_checksum + identifier + payload
    ) & 0xFFFFFFFF

    header = _HEADER.pack(
        _MAGIC,
        _VERSION,
        _BITORDER_LITTLE,
        height,
        width,
        len(identifier),
        len(payload),
        checksum,
    )
    return header + identifier + payload


def deserialize_validity_mask(
    packet: bytes | bytearray | memoryview,
    *,
    expected_image_id: str | None = None,
) -> np.ndarray:
    """Validate a packet and recover its 2D Boolean validity mask."""
    try:
        view = memoryview(packet)
    except TypeError as exc:
        raise TypeError("packet must be bytes-like") from exc

    if len(view) < _HEADER.size:
        raise ValueError("validity metadata packet is shorter than its header")

    (
        magic,
        version,
        bitorder,
        height,
        width,
        identifier_length,
        payload_length,
        checksum,
    ) = _HEADER.unpack(view[: _HEADER.size])

    if magic != _MAGIC:
        raise ValueError("invalid validity metadata magic bytes")
    if version != _VERSION:
        raise ValueError(f"unsupported validity metadata version: {version}")
    if bitorder != _BITORDER_LITTLE:
        raise ValueError(f"unsupported validity metadata bit order: {bitorder}")
    if height < 1 or width < 1 or identifier_length < 1:
        raise ValueError("invalid dimensions or image identifier in packet")

    expected_payload_length = (height * width + 7) // 8
    if payload_length != expected_payload_length:
        raise ValueError(
            "validity metadata payload length does not match mask dimensions"
        )

    expected_packet_length = _HEADER.size + identifier_length + payload_length
    if len(view) != expected_packet_length:
        raise ValueError(
            f"packet length mismatch: expected {expected_packet_length}, got {len(view)}"
        )

    identifier_start = _HEADER.size
    identifier_end = identifier_start + identifier_length
    try:
        image_id = bytes(view[identifier_start:identifier_end]).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 image identifier in packet") from exc

    if expected_image_id is not None and image_id != expected_image_id:
        raise ValueError(
            f"validity metadata image_id mismatch: expected {expected_image_id!r}, "
            f"received {image_id!r}"
        )

    identifier_bytes = bytes(view[identifier_start:identifier_end])
    payload = bytes(view[identifier_end:])
    header_without_checksum = _HEADER.pack(
        magic,
        version,
        bitorder,
        height,
        width,
        identifier_length,
        payload_length,
        0,
    )
    actual_checksum = zlib.crc32(
        header_without_checksum + identifier_bytes + payload
    ) & 0xFFFFFFFF
    if actual_checksum != checksum:
        raise ValueError("validity metadata checksum mismatch")

    bits = np.unpackbits(
        np.frombuffer(payload, dtype=np.uint8),
        count=height * width,
        bitorder="little",
    )
    return bits.reshape(height, width).astype(np.bool_, copy=False)



@dataclass(frozen=True)
class ParsedValidityMaskPacket:
    """CRC-verified packet that can provide small crops without unpacking all bits."""

    image_id: str
    height: int
    width: int
    payload: bytes

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def crop(
        self,
        y0: int,
        x0: int,
        crop_height: int,
        crop_width: int,
    ) -> np.ndarray:
        """Extract a Boolean rectangle directly from the packed row-major payload."""
        y0, x0 = int(y0), int(x0)
        crop_height, crop_width = int(crop_height), int(crop_width)

        if min(y0, x0) < 0 or min(crop_height, crop_width) < 1:
            raise ValueError("crop coordinates and dimensions must be positive")
        if y0 + crop_height > self.height or x0 + crop_width > self.width:
            raise ValueError(
                f"validity crop {(y0, x0, crop_height, crop_width)} exceeds "
                f"packet dimensions {self.shape}"
            )

        result = np.empty((crop_height, crop_width), dtype=np.bool_)
        for row in range(crop_height):
            first_bit = (y0 + row) * self.width + x0
            first_byte, bit_offset = divmod(first_bit, 8)
            needed_bits = bit_offset + crop_width
            byte_count = (needed_bits + 7) // 8
            packed = np.frombuffer(
                self.payload[first_byte:first_byte + byte_count],
                dtype=np.uint8,
            )
            unpacked = np.unpackbits(packed, bitorder="little")
            result[row] = unpacked[bit_offset:bit_offset + crop_width].astype(
                np.bool_, copy=False
            )
        return result


def parse_validity_mask_packet(
    packet: bytes | bytearray | memoryview,
    *,
    expected_image_id: str | None = None,
) -> ParsedValidityMaskPacket:
    """Validate packet framing, identity and CRC32 without unpacking the full mask."""
    try:
        view = memoryview(packet)
    except TypeError as exc:
        raise TypeError("packet must be bytes-like") from exc

    if len(view) < _HEADER.size:
        raise ValueError("validity metadata packet is shorter than its header")

    (
        magic,
        version,
        bitorder,
        height,
        width,
        identifier_length,
        payload_length,
        checksum,
    ) = _HEADER.unpack(view[:_HEADER.size])

    if magic != _MAGIC:
        raise ValueError("invalid validity metadata magic bytes")
    if version != _VERSION:
        raise ValueError(f"unsupported validity metadata version: {version}")
    if bitorder != _BITORDER_LITTLE:
        raise ValueError(f"unsupported validity metadata bit order: {bitorder}")
    if height < 1 or width < 1 or identifier_length < 1:
        raise ValueError("invalid dimensions or image identifier in packet")

    expected_payload_length = (height * width + 7) // 8
    if payload_length != expected_payload_length:
        raise ValueError(
            "validity metadata payload length does not match mask dimensions"
        )

    expected_packet_length = _HEADER.size + identifier_length + payload_length
    if len(view) != expected_packet_length:
        raise ValueError(
            f"packet length mismatch: expected {expected_packet_length}, got {len(view)}"
        )

    identifier_start = _HEADER.size
    identifier_end = identifier_start + identifier_length
    identifier_bytes = bytes(view[identifier_start:identifier_end])
    try:
        image_id = identifier_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 image identifier in packet") from exc

    if expected_image_id is not None and image_id != expected_image_id:
        raise ValueError(
            f"validity metadata image_id mismatch: expected {expected_image_id!r}, "
            f"received {image_id!r}"
        )

    payload = bytes(view[identifier_end:])
    header_without_checksum = _HEADER.pack(
        magic,
        version,
        bitorder,
        height,
        width,
        identifier_length,
        payload_length,
        0,
    )
    actual_checksum = zlib.crc32(
        header_without_checksum + identifier_bytes + payload
    ) & 0xFFFFFFFF
    if actual_checksum != checksum:
        raise ValueError("validity metadata checksum mismatch")

    return ParsedValidityMaskPacket(
        image_id=image_id,
        height=int(height),
        width=int(width),
        payload=payload,
    )

def validity_metadata_nbytes(mask: np.ndarray, *, image_id: str) -> int:
    """Return exact serialized packet size, including header and identifier."""
    return len(serialize_validity_mask(mask, image_id=image_id))
