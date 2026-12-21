"""Low-latency desktop observation and bounded input batches.

The Windows implementation uses GDI and user32 directly. The Linux implementation
is used inside a dedicated Xvfb computer, never against the user's X session.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import io
import os
import struct
import subprocess
import threading
import time
import zlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    width: int
    height: int
    screen_width: int
    screen_height: int
    rgb: bytes

    @property
    def id(self):
        return hashlib.blake2s(self.rgb, digest_size=12).hexdigest()

    def image_url(self):
        try:
            from PIL import Image
            output = io.BytesIO()
            Image.frombytes("RGB", (self.width, self.height), self.rgb).save(
                output, format="JPEG", quality=78, optimize=False
            )
            mime, payload = "image/jpeg", output.getvalue()
        except ImportError:
            def chunk(tag, data):
                return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
            stride = self.width * 3
            rows = b"".join(b"\0" + self.rgb[i:i + stride] for i in range(0, len(self.rgb), stride))
            payload = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
            payload += chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b"")
            mime = "image/png"
        return f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")


def windows_frame(max_width=1280):
    from ctypes import wintypes as w
    u, g = ctypes.windll.user32, ctypes.windll.gdi32
    u.SetProcessDPIAware()
    sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    if sw <= 0 or sh <= 0:
        raise RuntimeError("No interactive Windows desktop is available.")
    width = min(sw, max_width)
    height = max(1, round(sh * width / sw))
    def bind(lib, name, result, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
        return fn
    handle = w.HANDLE
    get_dc = bind(u, "GetDC", handle, w.HWND)
    release_dc = bind(u, "ReleaseDC", ctypes.c_int, w.HWND, handle)
    compatible_dc = bind(g, "CreateCompatibleDC", handle, handle)
    compatible_bitmap = bind(g, "CreateCompatibleBitmap", handle, handle, ctypes.c_int, ctypes.c_int)
    select = bind(g, "SelectObject", handle, handle, handle)
    delete_obj = bind(g, "DeleteObject", w.BOOL, handle)
    delete_dc = bind(g, "DeleteDC", w.BOOL, handle)
    stretch = bind(g, "StretchBlt", w.BOOL, handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, w.DWORD)
    class Header(ctypes.Structure):
        _fields_ = [("size", w.DWORD), ("width", w.LONG), ("height", w.LONG),
                    ("planes", w.WORD), ("bits", w.WORD), ("compression", w.DWORD),
                    ("size_image", w.DWORD), ("xppm", w.LONG), ("yppm", w.LONG),
                    ("used", w.DWORD), ("important", w.DWORD)]
    source = get_dc(None)
    dest = compatible_dc(source)
    bitmap = compatible_bitmap(source, width, height)
    if not source or not dest or not bitmap:
        if bitmap: delete_obj(bitmap)
        if dest: delete_dc(dest)
        if source: release_dc(None, source)
        raise RuntimeError("Cannot capture the interactive desktop")
    previous = select(dest, bitmap)
    try:
        if not stretch(dest, 0, 0, width, height, source, 0, 0, sw, sh, 0x00CC0020):
            raise RuntimeError("Windows screen capture failed")
        select(dest, previous)
        header = Header(ctypes.sizeof(Header), width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        pixels = ctypes.create_string_buffer(width * height * 4)
        dibits = bind(g, "GetDIBits", ctypes.c_int, handle, handle, w.UINT, w.UINT,
                      ctypes.c_void_p, ctypes.POINTER(Header), w.UINT)
        if dibits(dest, bitmap, 0, height, pixels, ctypes.byref(header), 0) != height:
            raise RuntimeError("Incomplete Windows screen capture")
        bgra = pixels.raw
        rgb = bytearray(width * height * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = bgra[2::4], bgra[1::4], bgra[0::4]
        return Frame(width, height, sw, sh, bytes(rgb))
    finally:
        select(dest, previous)
        delete_obj(bitmap)
        delete_dc(dest)
        release_dc(None, source)


def linux_frame(max_width=1280):
    if os.environ.get("SYTRA_DEDICATED_DESKTOP") != "1":
        raise RuntimeError("Linux screen control requires a dedicated desktop.")
    from PIL import ImageGrab
    image = ImageGrab.grab().convert("RGB")
    sw, sh = image.size
    image.thumbnail((max_width, 1000))
    return Frame(*image.size, sw, sh, image.tobytes())


KEYS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5b, "enter": 0x0d,
        "tab": 9, "esc": 27, "backspace": 8, "delete": 46, "space": 32,
        "left": 37, "up": 38, "right": 39, "down": 40, "home": 36, "end": 35,
        "pageup": 33, "pagedown": 34, **{f"f{i}": 111 + i for i in range(1, 13)}}
KEYS.update({chr(i).lower(): i for i in range(48, 58)})
KEYS.update({chr(i).lower(): i for i in range(65, 91)})


def key_names(value):
    keys = str(value).lower().split("+")
    if not 1 <= len(keys) <= 4 or any(key not in KEYS for key in keys):
        raise ValueError("Use a supported key or chord, e.g. ctrl+l, enter, esc")
    return keys


def validate_actions(actions, frame):
    if not isinstance(actions, list) or not 1 <= len(actions) <= 8:
        raise ValueError("Supply 1–8 actions per batch.")
    coordinate_actions = 0
    for action in actions:
        if not isinstance(action, dict):
            raise ValueError("Each action must be an object.")
        kind = action.get("type")
        if kind in ("click", "double_click", "scroll"):
            coordinate_actions += 1
            if coordinate_actions > 1:
                raise ValueError("Observe a fresh frame between separate pointer actions.")
            x, y = action.get("x"), action.get("y")
            if type(x) is not int or type(y) is not int or not (0 <= x < frame.width and 0 <= y < frame.height):
                raise ValueError("Coordinates must be pixels within the latest screenshot.")
            if kind == "scroll" and (type(action.get("amount")) is not int or not -12 <= action["amount"] <= 12):
                raise ValueError("Scroll amount must be an integer from -12 to 12.")
        elif kind == "type":
            if not isinstance(action.get("text"), str) or not 1 <= len(action["text"]) <= 2000:
                raise ValueError("Text must contain 1–2000 characters.")
        elif kind == "key":
            key_names(action.get("key"))
        elif kind == "wait":
            if type(action.get("ms")) is not int or not 0 <= action["ms"] <= 500:
                raise ValueError("Wait is limited to 500 ms.")
        else:
            raise ValueError(f"Unknown desktop action: {kind}")


def windows_action(action, frame):
    from ctypes import wintypes as w
    u = ctypes.windll.user32
    kind = action["type"]
    if kind in ("click", "double_click", "scroll"):
        u.SetCursorPos(round(action["x"] * frame.screen_width / frame.width),
                       round(action["y"] * frame.screen_height / frame.height))
        if kind == "scroll":
            u.mouse_event(0x0800, 0, 0, ctypes.c_ulong(action["amount"] * 120), 0)
        else:
            for _ in range(2 if kind == "double_click" else 1):
                u.mouse_event(2, 0, 0, 0, 0)
                u.mouse_event(4, 0, 0, 0, 0)
    elif kind == "key":
        keys = [KEYS[key] for key in key_names(action["key"])]
        for key in keys:
            u.keybd_event(key, 0, 0, 0)
        for key in reversed(keys):
            u.keybd_event(key, 0, 2, 0)
    elif kind == "type":
        class KeyInput(ctypes.Structure):
            _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD),
                        ("time", w.DWORD), ("extra", ctypes.c_size_t)]
        class InputUnion(ctypes.Union):
            _fields_ = [("key", KeyInput), ("padding", ctypes.c_size_t * 4)]
        class Input(ctypes.Structure):
            _fields_ = [("kind", w.DWORD), ("data", InputUnion)]
        units = struct.unpack("<" + "H" * (len(action["text"].encode("utf-16-le")) // 2),
                              action["text"].encode("utf-16-le"))
        events = []
        for code in units:
            for flags in (4, 6):
                event = Input()
                event.kind, event.data.key = 1, KeyInput(0, code, flags, 0, 0)
                events.append(event)
        array = (Input * len(events))(*events)
        if u.SendInput(len(events), ctypes.byref(array), ctypes.sizeof(Input)) != len(events):
            raise RuntimeError("Windows rejected keyboard input.")
    elif kind == "wait":
        time.sleep(action["ms"] / 1000)


def linux_action(action, frame):
    kind = action["type"]
    if kind == "wait":
        time.sleep(action["ms"] / 1000)
        return
    if kind in ("click", "double_click", "scroll"):
        command = ["mousemove", str(round(action["x"] * frame.screen_width / frame.width)),
                   str(round(action["y"] * frame.screen_height / frame.height))]
        if kind == "scroll":
            command += ["click", "--repeat", str(abs(action["amount"])), "4" if action["amount"] > 0 else "5"]
        else:
            command += ["click", "--repeat", "2" if kind == "double_click" else "1", "1"]
    elif kind == "type":
        command = ["type", "--clearmodifiers", "--delay", "0", "--", action["text"]]
    else:
        mapping = {"enter": "Return", "esc": "Escape", "win": "Super", "pageup": "Prior",
                   "pagedown": "Next", "backspace": "BackSpace", "space": "space"}
        command = ["key", "--clearmodifiers", "+".join(mapping.get(k, k.capitalize() if len(k) > 1 and k not in ("ctrl", "alt", "shift") else k) for k in key_names(action["key"]))]
    subprocess.run(["xdotool", *command], check=True, timeout=5, capture_output=True)


class Desktop:
    def __init__(self, capture=None, execute=None):
        self.capture = capture or (windows_frame if os.name == "nt" else linux_frame)
        self.execute = execute or (windows_action if os.name == "nt" else linux_action)
        self.lock = threading.Lock()
        self.frame = None
        self.observed_at = 0.0

    def _observe(self):
        start = time.perf_counter()
        self.frame = self.capture()
        self.observed_at = time.monotonic()
        image = self.frame.image_url()
        return {"frame_id": self.frame.id, "width": self.frame.width, "height": self.frame.height,
                "image_url": image, "capture_ms": round((time.perf_counter() - start) * 1000, 1)}

    def observe(self):
        with self.lock:
            return self._observe()

    def act(self, frame_id, actions, cancel=lambda: False):
        with self.lock:
            if self.frame is None or frame_id != self.frame.id or time.monotonic() - self.observed_at > 120:
                raise ValueError("Desktop observation expired; observe again before acting.")
            validate_actions(actions, self.frame)
            latest = self.capture()
            if (latest.width, latest.height, latest.screen_width, latest.screen_height) != (
                self.frame.width, self.frame.height, self.frame.screen_width, self.frame.screen_height
            ):
                raise ValueError("Display changed; observe again.")
            # Fail closed when the target region changed between observation and input.
            for action in actions:
                if action["type"] in ("click", "double_click"):
                    x, y = action["x"], action["y"]
                    offset = (y * latest.width + x) * 3
                    if max(abs(a - b) for a, b in zip(latest.rgb[offset:offset + 3], self.frame.rgb[offset:offset + 3])) > 65:
                        raise ValueError("Target changed; observe again before clicking.")
            start = time.perf_counter()
            executed = 0
            for action in actions:
                if cancel() or (os.name == "nt" and ctypes.windll.user32.GetAsyncKeyState(27) & 0x8000):
                    break
                self.execute(action, latest)
                executed += 1
            result = self._observe()
            result.update(executed=executed, action_ms=round((time.perf_counter() - start) * 1000, 1))
            return result
