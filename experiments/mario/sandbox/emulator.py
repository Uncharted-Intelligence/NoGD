"""Minimal headless libretro frontend. One native process per scored attempt."""
import ctypes as c
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .paths import LOCAL

P, U, Z, B = c.c_void_p, c.c_uint, c.c_size_t, c.c_bool


class Info(c.Structure):
    _fields_ = [(n, t) for n, t in (("name", c.c_char_p), ("version", c.c_char_p),
                                      ("extensions", c.c_char_p), ("fullpath", B), ("block", B))]


class Game(c.Structure):
    _fields_ = [("path", c.c_char_p), ("data", P), ("size", Z), ("meta", c.c_char_p)]


def identity(path):
    lib = c.CDLL(str(path))
    info = Info()
    lib.retro_get_system_info(c.byref(info))
    return [info.name.decode(), info.version.decode()]


class Console:
    def __init__(self, core, content, suffix="nes", video=None):
        LOCAL.mkdir(exist_ok=True)
        self.dir = TemporaryDirectory(dir=LOCAL)
        folder = Path(self.dir.name)
        cart = folder / ("game." + suffix)
        cart.write_bytes(content)
        self.lib = c.CDLL(str(core))
        self.mask = 0
        self.pixfmt = 0
        self.video = video
        self.callbacks = []
        # These bytes must outlive callbacks which hand pointers to the core.
        system = os.fsencode(folder)
        options = {b"fceumm_region": b"NTSC", b"fceumm_ramstate": b"fill $00",
                   b"fceumm_overscan": b"disabled"}
        options.update({b"fceumm_overscan_" + side: b"0" for side in
                        (b"h_left", b"h_right", b"v_top", b"v_bottom")})

        def env(cmd, arg):
            if cmd in (9, 31):  # system / save directory
                c.cast(arg, c.POINTER(c.c_char_p))[0] = system
                return True
            if cmd == 10:  # SET_PIXEL_FORMAT
                self.pixfmt = c.cast(arg, c.POINTER(U))[0]
                return self.pixfmt <= 2
            if cmd == 15:  # GET_VARIABLE
                pair = c.cast(arg, c.POINTER(c.c_char_p))
                value = options.get(pair[0])
                if value is not None:
                    pair[1] = value
                    return True
            if cmd == 17:  # GET_VARIABLE_UPDATE
                c.cast(arg, c.POINTER(B))[0] = False
                return True
            if cmd == 3:  # GET_CAN_DUPE
                c.cast(arg, c.POINTER(B))[0] = True
                return True
            return False

        def screen(ptr, w, h, pitch):
            if self.video is not None and ptr:
                self.video(self.pixfmt, w, h, pitch, c.string_at(ptr, h*pitch))

        def button(port, device, index, key):
            return int(port == 0 and device == 1 and index == 0 and bool(self.mask & (1 << key)))

        def bind(name, typ, fn):
            cb = typ(fn)
            self.callbacks.append(cb)
            getattr(self.lib, "retro_set_" + name)(cb)
        bind("environment", c.CFUNCTYPE(B, U, P), env)
        bind("video_refresh", c.CFUNCTYPE(None, P, U, U, Z), screen)
        bind("audio_sample", c.CFUNCTYPE(None, c.c_int16, c.c_int16), lambda *_: None)
        bind("audio_sample_batch", c.CFUNCTYPE(Z, P, Z), lambda _, n: n)
        bind("input_poll", c.CFUNCTYPE(None), lambda: None)
        bind("input_state", c.CFUNCTYPE(c.c_int16, U, U, U, U), button)
        self.lib.retro_init()
        self.lib.retro_load_game.restype = B
        self.loaded = self.lib.retro_load_game(c.byref(Game(os.fsencode(cart), None, 0, None)))
        if not self.loaded:
            self.close()
            raise ValueError("FCEUmm could not load local image")
        self.lib.retro_set_controller_port_device(0, 1)
        self.lib.retro_get_memory_size.restype = Z
        self.lib.retro_get_memory_data.restype = P
        if self.lib.retro_get_memory_size(2) != 2048 or self.lib.retro_get_region() != 0:
            self.close()
            raise ValueError("expected NTSC console with 2 KiB of CPU RAM")
        self.ram = (c.c_ubyte * 2048).from_address(self.lib.retro_get_memory_data(2))

    def tick(self, mask=0):
        self.mask = mask
        self.lib.retro_run()

    def close(self):
        if self.loaded:
            self.lib.retro_unload_game()
        self.lib.retro_deinit()
        self.dir.cleanup()
        self.callbacks.clear()
