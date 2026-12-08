"""Privileged stage selection and judging. The policy receives none of this state."""
from dataclasses import asdict

from .images import word

MODE, TASK, ENGINE = 0x770, 0x772, 0x0e
WORLD, LEVEL, AREA, POINTER = 0x75f, 0x75c, 0x760, 0x750
SIZE, STATUS, LIVES = 0x754, 0x756, 0x75a


def enter(console, stage):
    r = console.ram

    def wait(condition, name, buttons=0):
        for _ in range(5400):
            if condition():
                return
            console.tick(buttons)
        raise RuntimeError(f"{name} did not complete: mode={r[MODE]} task={r[TASK]} "
                           f"engine={r[ENGINE]}")

    wait(lambda: r[MODE] == 0 and r[TASK] == 3
         and 0 < r[0x7a2] <= 0x18 and r[SIZE] == 1, "title")
    r[WORLD], r[LEVEL], r[AREA] = stage.world, stage.level, stage.area
    wait(lambda: r[MODE] == 1, "new game", 1 << 3)
    wait(lambda: r[MODE] == 1 and r[TASK] == 3, "initialize area")
    observed = (r[WORLD], r[LEVEL], r[AREA], r[POINTER], word(r, 0xe7), word(r, 0xe9))
    expected = (stage.world, stage.level, stage.area, stage.pointer, stage.terrain + 2, stage.enemies)
    if observed != expected:
        raise RuntimeError(f"wrong initialized stage {observed} != {expected}")
    if (r[SIZE], r[STATUS], r[0x753], r[0x75b], r[0x71a]) != (1, 0, 0, 0, 0):
        raise RuntimeError("wrong player, start page, or checkpoint")
    return {**asdict(stage), "observed_dispatch": list(observed),
            "small_mario": True, "camera_page": r[0x71a], "lives_byte": r[LIVES]}


def judge(before, after, stage):
    # SMB1 enters mode 2 directly in HandleAxeMetatile. A flag clear
    # advances the dash number from PlayerEndLevel.
    if after[0x759]:
        return "timeout"
    if after[ENGINE] in (6, 11) or after[LIVES] < before[LIVES] or after[MODE] == 3:
        return "death"
    if after[WORLD] != stage.world:
        return "warp"
    if before[ENGINE] == 8 and after[ENGINE] == 3 and before[0x6d6]:
        return "warp"
    if before[MODE] == 1 and after[MODE] == 2 and before[ENGINE] == 8 and after[TASK] == 0:
        if after[LEVEL] == stage.level and any(before[i] == 0xc5 and after[i] == 0
                                               for i in range(0x500, 0x6a0)):
            return "axe_clear"
        return "unverified_victory"
    if after[LEVEL] != stage.level:
        if (before[ENGINE] == 5 and before[MODE] == after[MODE] == 1
                and after[LEVEL] == stage.level + 1 and after[TASK] == 0):
            return "flag_clear"
        return "warp"
    return None
