import ctypes, json, mmap, os, subprocess, sys, time
sys.path.insert(0,r'E:\qwen4-boom-assistant')
import windows_file_backed_attribution as w
path=r'E:\qwen4-boom-assistant\fileattrib_control.bin'
size=1024*1024
with open(path,'wb') as f:f.write(b'\0'*size)
child_code=r'''
import mmap,time,os,sys
path=r"E:\qwen4-boom-assistant\fileattrib_control.bin"
f=open(path,"r+b")
m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_WRITE)
# touch pages 0 and 128 only (512 KiB apart)
m[0]=1; m[128*4096]=1
print(os.getpid(),flush=True)
time.sleep(60)
'''
p=subprocess.Popen([sys.executable,'-c',child_code],stdout=subprocess.PIPE,text=True)
pid=int(p.stdout.readline().strip())
time.sleep(1)
try:
 res=w.scan_process_memory_fast(pid,max_regions=20000,target_path=path)
 res['child_pid']=pid
 # independent working set bytes for process
 import psutil
 proc=psutil.Process(pid); res['psutil_rss_bytes']=proc.memory_info().rss
 res['expected_minimum_resident_mapped_bytes']=8192
 res['validation_status']='PASS_WINDOWS_WORKING_SET_PROTOTYPE_SCAN' if res.get('target_resident_mapped_or_image_bytes',0)>=8192 and res.get('query_errors',0)==0 else 'FAIL_OR_INCOMPLETE'
 print(json.dumps(res,indent=2))
 open(r'E:\qwen4-boom-assistant\fileattrib_windows_validation.json','w').write(json.dumps(res,indent=2)+'\n')
finally:
 p.terminate()
 try:p.wait(5)
 except:p.kill()
