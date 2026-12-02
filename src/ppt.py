"""Find the PowerPoint slideshow window and send it key presses (Windows, ctypes only).

Keys are posted straight to the slideshow window handle with PostMessage, never typed into whatever has
focus. Measured on Office 16: PowerPoint acts on a posted key only while the slideshow is the focused
window, so send_key sends only then and otherwise does nothing (no key can land in another window).
"""
import ctypes
from ctypes import wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
user32.PostMessageW.restype = wt.BOOL
user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
user32.IsWindowVisible.argtypes = [wt.HWND]
user32.MapVirtualKeyW.argtypes = [wt.UINT, wt.UINT]
user32.IsWindow.argtypes = [wt.HWND]
user32.GetForegroundWindow.restype = wt.HWND
EnumProc = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
user32.EnumWindows.argtypes = [EnumProc, wt.LPARAM]

WM_KEYDOWN, WM_KEYUP = 0x100, 0x101
VK_LEFT, VK_RIGHT = 0x25, 0x27
SLIDESHOW_CLASS = "screenClass"  # window class of PowerPoint's full-screen slideshow (2013 and later)


def find_slideshow():
    """Handle of the running slideshow window, or None."""
    found = []

    @EnumProc
    def visit(hwnd, _):
        buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, buf, 64)
        if buf.value == SLIDESHOW_CLASS and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(visit, 0)
    return found[0] if found else None


def slideshow_focused():
    """The slideshow window if it is the focused window, else None."""
    ss = find_slideshow()
    return ss if ss and user32.GetForegroundWindow() == ss else None


def send_key(hwnd, vk):
    """Post a key press to the slideshow. Refuses unless hwnd is the live, focused slideshow window."""
    if not hwnd or hwnd != slideshow_focused():
        return False
    scan = user32.MapVirtualKeyW(vk, 0)
    down = 1 | (scan << 16) | (1 << 24)  # arrow keys are "extended" keys
    ok = user32.PostMessageW(hwnd, WM_KEYDOWN, vk, down)
    return bool(user32.PostMessageW(hwnd, WM_KEYUP, vk, down | 0xC0000000)) and bool(ok)
