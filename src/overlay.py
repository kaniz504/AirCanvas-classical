"""Transparent, click-through, always-on-top overlay window for Windows (ctypes only, no new dependency).

The window is layered with per-pixel alpha (smooth glow), never takes focus and lets every mouse click
through to whatever is under it, so it can sit on top of a PowerPoint slideshow.
Also holds global hotkeys: the overlay never has focus, so ordinary key presses reach PowerPoint, not us.
"""
import ctypes
from ctypes import wintypes as wt

import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

WS_POPUP = 0x80000000
WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = 0x8, 0x20, 0x80
WS_EX_LAYERED, WS_EX_NOACTIVATE = 0x80000, 0x08000000
SW_SHOWNOACTIVATE, ULW_ALPHA, AC_SRC_ALPHA = 4, 2, 1
HWND_TOPMOST = wt.HWND(-1)
SWP_NOSIZE, SWP_NOMOVE, SWP_NOACTIVATE = 1, 2, 0x10
WM_HOTKEY, PM_REMOVE = 0x312, 1
MOD_CONTROL, MOD_ALT = 2, 1


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [("cbSize", wt.UINT), ("style", wt.UINT), ("lpfnWndProc", ctypes.c_void_p), ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON), ("hCursor", wt.HANDLE),
                ("hbrBackground", wt.HBRUSH), ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR),
                ("hIconSm", wt.HICON)]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                ("biClrImportant", wt.DWORD)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


# 64-bit safe signatures: without them ctypes truncates window/DC handles to 32 bits
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wt.ATOM
user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
user32.CreateWindowExW.restype = wt.HWND
user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.DefWindowProcW.restype = wt.LPARAM
user32.ShowWindow.argtypes = [wt.HWND, ctypes.c_int]
user32.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.UpdateLayeredWindow.argtypes = [wt.HWND, wt.HDC, ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE), wt.HDC,
                                       ctypes.POINTER(wt.POINT), wt.COLORREF, ctypes.POINTER(BLENDFUNCTION), wt.DWORD]
user32.DestroyWindow.argtypes = [wt.HWND]
user32.PeekMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT, wt.UINT]
user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
gdi32.CreateCompatibleDC.restype = wt.HDC
gdi32.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
gdi32.CreateDIBSection.restype = wt.HBITMAP
gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
gdi32.SelectObject.restype = wt.HGDIOBJ
gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wt.HDC]
kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
kernel32.GetModuleHandleW.restype = wt.HINSTANCE

WNDPROC = ctypes.WINFUNCTYPE(wt.LPARAM, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
_pressed = []  # hotkey ids waiting to be collected by Overlay.pump()


def _proc(hwnd, msg, wparam, lparam):
    # Hotkeys are bound to this window and recorded here, not read from the thread queue: cv2.waitKey runs its own
    # message loop on this thread and would silently swallow thread-queue hotkeys. Any loop that dispatches
    # messages reaches this function.
    if msg == WM_HOTKEY:
        _pressed.append(wparam)
        return 0
    return user32.DefWindowProcW(hwnd, msg, wparam, lparam)


_wndproc = WNDPROC(_proc)  # module-level: must not be garbage collected


def screen_size():
    """Primary screen size in real pixels."""
    user32.SetProcessDPIAware()  # without this a scaled display reports a smaller, virtual size
    return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


class Overlay:
    """Full-screen layered window. update() takes a premultiplied BGRA uint8 array of shape (h, w, 4)."""

    def __init__(self):
        self.w, self.h = screen_size()
        # One pixel short of the monitor: a window that covers it exactly makes Explorer treat it as a full-screen app
        # and take the taskbar off "always on top", so a maximized window then hides the taskbar. (Costs a 1 px strip.)
        self.h -= 1
        hinst = kernel32.GetModuleHandleW(None)
        wc = WNDCLASSEXW(cbSize=ctypes.sizeof(WNDCLASSEXW), lpfnWndProc=ctypes.cast(_wndproc, ctypes.c_void_p),
                         hInstance=hinst, lpszClassName="AirCanvasOverlay")
        user32.RegisterClassExW(ctypes.byref(wc))  # fails harmlessly if already registered in this process
        style = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        self.hwnd = user32.CreateWindowExW(style, "AirCanvasOverlay", "AirCanvas overlay", WS_POPUP, 0, 0,
                                           self.w, self.h, None, None, hinst, None)
        if not self.hwnd:
            raise OSError(f"Could not create the overlay window (error {ctypes.get_last_error()})")
        self.memdc = gdi32.CreateCompatibleDC(None)
        bmi = BITMAPINFOHEADER(biSize=ctypes.sizeof(BITMAPINFOHEADER), biWidth=self.w, biHeight=-self.h,  # top-down
                               biPlanes=1, biBitCount=32)
        self.bits = ctypes.c_void_p()
        self.bitmap = gdi32.CreateDIBSection(self.memdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        gdi32.SelectObject(self.memdc, self.bitmap)
        self.hotkeys = []
        user32.ShowWindow(self.hwnd, SW_SHOWNOACTIVATE)  # shown without taking focus from PowerPoint
        self.update(np.zeros((self.h, self.w, 4), np.uint8))

    def update(self, bgra):
        assert bgra.shape == (self.h, self.w, 4) and bgra.dtype == np.uint8 and bgra.flags["C_CONTIGUOUS"]
        ctypes.memmove(self.bits, bgra.ctypes.data, bgra.nbytes)
        blend = BLENDFUNCTION(0, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow(self.hwnd, None, ctypes.byref(wt.POINT(0, 0)), ctypes.byref(wt.SIZE(self.w, self.h)),
                                   self.memdc, ctypes.byref(wt.POINT(0, 0)), 0, ctypes.byref(blend), ULW_ALPHA)

    def raise_topmost(self):
        """Call now and then: starting a slideshow can push other windows above ours."""
        user32.SetWindowPos(self.hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE)

    def add_hotkey(self, hid, vk):
        """Global Ctrl+Alt+<vk> hotkey. Returns False if another program already owns it."""
        ok = bool(user32.RegisterHotKey(self.hwnd, hid, MOD_CONTROL | MOD_ALT, vk))
        if ok:
            self.hotkeys.append(hid)
        return ok

    def pump(self):
        """Handle window messages; returns the ids of the hotkeys pressed since the last call."""
        msg = wt.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        pressed, _pressed[:] = list(_pressed), []
        return pressed

    def close(self):
        for hid in self.hotkeys:
            user32.UnregisterHotKey(self.hwnd, hid)
        user32.DestroyWindow(self.hwnd)
        gdi32.DeleteObject(self.bitmap)
        gdi32.DeleteDC(self.memdc)
