import ctypes, time
from ctypes import wintypes
pdh = ctypes.WinDLL('pdh')
PDH_FMT_LARGE = 0x00000400
class PDH_FMT_COUNTERVALUE(ctypes.Union):
    _fields_ = [('longValue', wintypes.LONG), ('doubleValue', ctypes.c_double), ('largeValue', ctypes.c_longlong)]
query=ctypes.c_void_p(); counter=ctypes.c_void_p()
print('open',hex(pdh.PdhOpenQueryW(None,0,ctypes.byref(query))))
path=r'\PhysicalDisk(2 E:)\Disk Read Bytes/sec'
print('add',hex(pdh.PdhAddEnglishCounterW(query,path,0,ctypes.byref(counter))&0xffffffff))
for z in range(2):
 print('collect',hex(pdh.PdhCollectQueryData(query)&0xffffffff));time.sleep(.2)
v=PDH_FMT_COUNTERVALUE(); typ=wintypes.DWORD()
st=pdh.PdhGetFormattedCounterValue(counter,PDH_FMT_LARGE,ctypes.byref(typ),ctypes.byref(v))
print('value',hex(st&0xffffffff),v.largeValue,'type',typ.value)
pdh.PdhCloseQuery(query)
