"""MP3 frame parsing utilities."""

from dataclasses import dataclass
from typing import BinaryIO, Iterator


class MP3ParsingError(RuntimeError):
    """Raised when the stream cannot be interpreted as MP3 audio."""


@dataclass(frozen=True)
class MP3FrameHeader:
    """Metadata decoded from an MP3 frame header."""

    version: str
    layer: str
    bitrate_kbps: int
    sample_rate_hz: int
    padding: int
    channel_mode: str
    protection_absent: bool
    frame_length: int


@dataclass(frozen=True)
class MP3Frame:
    """An MP3 frame along with its decoded header metadata."""

    offset: int
    header: MP3FrameHeader
    frame_bytes: bytes

    def __bytes__(self) -> bytes:  # pragma: no cover - trivial
        return self.frame_bytes


_VERSION_MAP = {
    0b00: "MPEG Version 2.5",
    0b01: "reserved",
    0b10: "MPEG Version 2",
    0b11: "MPEG Version 1",
}

_LAYER_MAP = {
    0b01: "Layer III",
    0b10: "Layer II",
    0b11: "Layer I",
}

_CHANNEL_MODE_MAP = {
    0b00: "Stereo",
    0b01: "Joint stereo",
    0b10: "Dual channel",
    0b11: "Single channel",
}

_BITRATE_TABLE = {
    ("MPEG Version 1", "Layer I"): [
        None,
        32,
        64,
        96,
        128,
        160,
        192,
        224,
        256,
        288,
        320,
        352,
        384,
        416,
        448,
        None,
    ],
    ("MPEG Version 1", "Layer II"): [
        None,
        32,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        160,
        192,
        224,
        256,
        320,
        384,
        None,
    ],
    ("MPEG Version 1", "Layer III"): [
        None,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        160,
        192,
        224,
        256,
        320,
        None,
    ],
    ("MPEG Version 2", "Layer I"): [
        None,
        32,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        224,
        256,
        None,
    ],
    ("MPEG Version 2", "Layer II"): [
        None,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        None,
    ],
    ("MPEG Version 2", "Layer III"): [
        None,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        None,
    ],
    ("MPEG Version 2.5", "Layer I"): [
        None,
        32,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        224,
        256,
        None,
    ],
    ("MPEG Version 2.5", "Layer II"): [
        None,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        None,
    ],
    ("MPEG Version 2.5", "Layer III"): [
        None,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        None,
    ],
}

_SAMPLE_RATE_TABLE = {
    "MPEG Version 1": [44100, 48000, 32000, None],
    "MPEG Version 2": [22050, 24000, 16000, None],
    "MPEG Version 2.5": [11025, 12000, 8000, None],
}


def iter_mp3_frames(fileobj: BinaryIO) -> Iterator[MP3Frame]:
    """Yield MP3 frames from *fileobj* without relying on third-party libraries."""

    if not (hasattr(fileobj, "seek") and hasattr(fileobj, "tell")):
        raise TypeError("fileobj must support seek() and tell()")

    _skip_id3v2_tag(fileobj)

    buffer = bytearray(fileobj.read(4))
    if len(buffer) < 4:
        return

    while True:
        try:
            header = _parse_header(bytes(buffer))
        except MP3ParsingError:
            next_byte = fileobj.read(1)
            if not next_byte:
                return
            buffer = buffer[1:] + next_byte
            continue

        rest_size = header.frame_length - 4
        frame_payload = fileobj.read(rest_size)
        if len(frame_payload) != rest_size:
            return

        frame_offset = fileobj.tell() - header.frame_length
        yield MP3Frame(
            offset=frame_offset,
            header=header,
            frame_bytes=bytes(buffer + frame_payload),
        )

        buffer = bytearray(fileobj.read(4))
        if len(buffer) < 4:
            return


def _skip_id3v2_tag(fileobj: BinaryIO) -> None:
    start_pos = fileobj.tell()
    header = fileobj.read(10)
    if len(header) < 10 or not header.startswith(b"ID3"):
        fileobj.seek(start_pos)
        return

    tag_size = _synchsafe_to_int(header[6:10])
    flags = header[5]
    to_skip = tag_size
    if flags & 0x10:  # footer present
        to_skip += 10

    fileobj.seek(start_pos + 10 + to_skip)


def _synchsafe_to_int(raw: bytes) -> int:
    value = 0
    for byte in raw:
        value = (value << 7) | (byte & 0x7F)
    return value


def _parse_header(raw_header: bytes) -> MP3FrameHeader:
    if len(raw_header) != 4:
        raise MP3ParsingError("frame header must be exactly 4 bytes")

    header_bits = int.from_bytes(raw_header, "big")

    if (header_bits >> 21) & 0x7FF != 0x7FF:
        raise MP3ParsingError("missing frame sync")

    version_id = (header_bits >> 19) & 0x3
    layer_id = (header_bits >> 17) & 0x3
    protection_bit = (header_bits >> 16) & 0x1
    bitrate_index = (header_bits >> 12) & 0xF
    sample_rate_index = (header_bits >> 10) & 0x3
    padding_bit = (header_bits >> 9) & 0x1
    channel_mode_index = (header_bits >> 6) & 0x3

    version = _VERSION_MAP.get(version_id)
    if not version or version == "reserved":
        raise MP3ParsingError("unsupported MPEG version")

    layer = _LAYER_MAP.get(layer_id)
    if not layer:
        raise MP3ParsingError("unsupported layer")

    bitrate = _lookup_bitrate(version, layer, bitrate_index)
    sample_rate = _lookup_sample_rate(version, sample_rate_index)
    channel_mode = _CHANNEL_MODE_MAP[channel_mode_index]

    padding = int(padding_bit)
    protection_absent = bool(protection_bit)

    frame_length = _calculate_frame_length(
        version, layer, bitrate, sample_rate, padding
    )

    return MP3FrameHeader(
        version=version,
        layer=layer,
        bitrate_kbps=bitrate,
        sample_rate_hz=sample_rate,
        padding=padding,
        channel_mode=channel_mode,
        protection_absent=protection_absent,
        frame_length=frame_length,
    )


def _lookup_bitrate(version: str, layer: str, index: int) -> int:
    if index == 0 or index == 0xF:
        raise MP3ParsingError("invalid bitrate index")

    key = (version, layer)
    table = _BITRATE_TABLE.get(key)
    if not table:
        raise MP3ParsingError("missing bitrate table for version/layer combination")

    bitrate = table[index]
    if not bitrate:
        raise MP3ParsingError("unsupported bitrate")

    return bitrate


def _lookup_sample_rate(version: str, index: int) -> int:
    table = _SAMPLE_RATE_TABLE.get(version)
    if not table:
        raise MP3ParsingError("missing sample rate table for version")

    if index >= len(table):
        raise MP3ParsingError("invalid sample rate index")

    sample_rate = table[index]
    if not sample_rate:
        raise MP3ParsingError("unsupported sample rate")

    return sample_rate


def _calculate_frame_length(
    version: str, layer: str, bitrate_kbps: int, sample_rate_hz: int, padding: int
) -> int:
    bitrate = bitrate_kbps * 1000
    if layer == "Layer I":
        frame_length = ((12 * bitrate) // sample_rate_hz + padding) * 4
    elif layer == "Layer III" and version != "MPEG Version 1":
        frame_length = (72 * bitrate) // sample_rate_hz + padding
    else:
        frame_length = (144 * bitrate) // sample_rate_hz + padding

    if frame_length <= 4:
        raise MP3ParsingError("calculated frame length too small")

    return frame_length


__all__ = [
    "MP3FrameHeader",
    "MP3Frame",
    "MP3ParsingError",
    "iter_mp3_frames",
]
