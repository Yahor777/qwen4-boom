"""Minimum real Windows ABI probe, only its own allocated page."""
import ctypes
import json
from ctypes import wintypes
class WS(ctypes.Structure):
    _fields_=[("va",ctypes.c_void_p),("info",ctypes.c_size_t)]
k=ctypes.WinDLL("Kernel32.dll",use_last_error=True)
p=ctypes.WinDLL("Psapi.dll",use_last_error=True)
k.GetCurrentProcess.restype=wintypes.HANDLE
fn=k.K32QueryWorkingSetEx
fn.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD]
fn.restype=wintypes.BOOL
buf=ctypes.create_string_buffer(4096)
buf[0]=b'X'
ws=WS(ctypes.addressof(buf),0)
ok=bool(fn(k.GetCurrentProcess(),ctypes.byref(ws),ctypes.sizeof(ws)))
assert ok and ws.info&1
print(json.dumps({"kernel32_K32QueryWorkingSetEx":True,"psapi_QueryWorkingSetEx":hasattr(p,"QueryWorkingSetEx"),"psapi_K32QueryWorkingSetEx":hasattr(p,"K32QueryWorkingSetEx"),"own_page_abi":ok,"own_page_valid_bit":bool(ws.info&1),"struct_bytes":ctypes.sizeof(WS)}))
