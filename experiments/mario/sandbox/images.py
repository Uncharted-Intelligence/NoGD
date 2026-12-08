"""Evaluator-only release identities and native area address tables."""
import hashlib
import re
from dataclasses import dataclass

from .paths import NES

NES_PAYLOAD = "facee9c577a5262dbe33ac4930bb0b58c8c037f7"


def validate(key, raw):
    if key == NES:
        ok = (len(raw) == 40976 and raw[:6] == b"NES\x1a\x02\x01" and
              hashlib.sha1(raw[16:]).hexdigest() == NES_PAYLOAD)
        # Canonical mapper 0, vertical mirroring. Ignore archival header padding.
        if ok:
            return b"NES\x1a\x02\x01\x01" + bytes(9) + raw[16:]
    else:
        raise ValueError(key)
    raise ValueError("unsupported release or file format: " + key)


def word(data, offset):
    return int.from_bytes(data[offset:offset + 2], "little")


def locate(image, pattern):
    matches = list(re.finditer(pattern, image, re.DOTALL))
    if len(matches) != 1:
        raise ValueError("expected one native loader signature, found " + str(len(matches)))
    return [int.from_bytes(b, "little") for b in matches[0].groups()]


@dataclass(frozen=True)
class Stage:
    game: str
    world: int
    level: int
    area: int
    pointer: int
    terrain: int
    enemies: int


def stage_info(label, raw):
    game, part = label.split("/")
    w, lv = part.split("-")
    world = int(w) - 1
    level = int(lv) - 1
    if not (game == NES and 0 <= world < 8 and 0 <= level < 4):
        raise ValueError(label)
    image = bytearray(65536)
    image[0x8000:] = raw[16:16 + 32768]

    # Decode operands of FindAreaPointer and GetAreaDataAddrs from the supplied
    # release. Only dispatch tables and addresses enter the start certificate.
    worlds, areas = locate(image, rb'\xac\x5f\x07\xb9(..)\x18\x6d\x60\x07\xa8\xb9(..)\x60')
    first = areas + image[worlds + world]
    # Some -2 stages have an automatic pipe-cutscene area preceding the main
    # area. Start at the cutscene; the internal indices for -3/-4 shift by one.
    area = level + int(level >= 2 and image[first + 1] == 0x29)
    pointer = image[first + area]
    family, index = (pointer >> 5) & 3, pointer & 31

    def address(zplo):
        lo, hi = bytes([zplo]), bytes([zplo + 1])
        prefix = rb'\xb9(..)\x18\x6d\x4f\x07'
        group, low, high = locate(image, prefix + rb'\xa8\xb9(..)\x85' + lo + rb'\xb9(..)\x85' + hi)
        i = image[group + family] + index
        return image[low + i] + (image[high + i] << 8)

    return Stage(game, world, level, area, pointer, address(0xe7), address(0xe9))
