"""Prospective native judge, with an additional left-foot axe witness."""

from .stages import AREA, ENGINE, LEVEL, MODE, TASK, WORLD, judge


def foot_tiles(ram, x, y):
    row = (y + 32) // 16 - 2
    if not 0 <= row < 13:
        return []

    def tile(offset):
        col = ((x + offset) // 16) % 32
        address = 0x500 + 208 * (col // 16) + 16 * row + col % 16
        return dict(offset=offset, address=address, metatile=ram[address])

    return [tile(3), tile(12)]


def native_outcome(before, after, stage):
    result = judge(before, after, stage)
    if result != "unverified_victory":
        return result
    x = after[109] * 256 + after[134]
    y = (after[181] - 1) * 256 + after[206]
    contact = foot_tiles(before, x, y)
    axe = 0xC5
    # With the axe under the left foot only, the engine tests the left tile,
    # but ErACM writes through the pointer left by the right-foot sample.
    if (
        len(contact) == 2
        and contact[0]["metatile"] == axe
        and contact[1]["metatile"] != axe
        and after[contact[1]["address"]] == 0
        and after[0x57] == 0x18
        and before[MODE] == 1
        and before[ENGINE] == 8
        and after[MODE] == 2
        and after[TASK] == 0
        and before[WORLD] == after[WORLD] == stage.world
        and before[LEVEL] == after[LEVEL] == stage.level
        and before[AREA] == after[AREA] == stage.area
    ):
        return "axe_clear"
    return result
