import ctypes, time
from ctypes import wintypes

pdh = ctypes.WinDLL('pdh')
PDH_FMT_LARGE = 0x00000400
PDH_MORE_DATA = -2147481647  # 0x800007D1 as signed DWORD

class PDH_FMT_COUNTERVALUE(ctypes.Union):
    _fields_ = [('longValue', wintypes.LONG), ('doubleValue', ctypes.c_double), ('largeValue', ctypes.c_longlong)]

class PDH_FMT_COUNTERVALUE_ITEM(ctypes.Structure):
    _fields_ = [('szName', wintypes.LPWSTR), ('FmtValue', PDH_FMT_COUNTERVALUE)]

query = ctypes.c_void_p()
status = pdh.PdhOpenQueryW(None, 0, ctypes.byref(query))
print('open', hex(status & 0xffffffff), query)
counter = ctypes.c_void_p()
path = r'\PhysicalDisk(*)\Disk Read Bytes/sec'
status = pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter))
print('add', hex(status & 0xffffffff), counter)
for sample in range(2):
    status = pdh.PdhCollectQueryData(query)
    print('collect', sample, hex(status & 0xffffffff))
    time.sleep(0.2)
size = wintypes.DWORD(0)
count = wintypes.DWORD(0)
status = pdh.PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
print('arraysize', hex(status & 0xffffffff), size.value, count.value)
if status == PDH_MORE_DATA or size.value:
    buf = ctypes.create_string_buffer(size.value)
    status = pdh.PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), ctypes.byref(buf))
    print('array', hex(status & 0xffffffff), size.value, count.value)
    item_size = ctypes.sizeof(PDH_FMT_COUNTERVALUE_ITEM)
    for i in range(count.value):
        item = PDH_FMT_COUNTERVALUE_ITEM.from_buffer_copy(bytes(buf.raw[i*item_size:(i+1)*item_size]))
        print('instance', item.szName, item.FmtValue.largeValue)
pdh.PdhCloseQuery(query)
