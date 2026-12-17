"""Build isolated diagnostic runtime from exact existing Windows objects. No original tree edits."""
from pathlib import Path
import os, shutil, hashlib, difflib, json, xml.etree.ElementTree as ET, psutil, subprocess, sys
D=Path(__file__).resolve().parent
S=Path("E:/qwen4-boom-llama.cpp-stream-worktree")
B=Path("E:/qwen4-boom-llama.cpp-build-stream-avx2")
P=D.parent
G=2**30
psutil.Process().cpu_affinity([0,1,2,3])
assert set(psutil.Process().cpu_affinity())=={0,1,2,3}
if psutil.virtual_memory().available<6*G: raise RuntimeError("low RAM")
if any(p.name().lower() in {"cl.exe","link.exe","msbuild.exe","cmake.exe"} for p in psutil.process_iter()):raise RuntimeError("other build active")
for sub in ("bin","obj"):
    p=D/sub
    if p.exists() and any(p.iterdir()):raise RuntimeError("build artifacts already exist")
    p.mkdir(exist_ok=True)
src=S/"src/llama-mmap.cpp"
original=src.read_text(encoding="utf-8")
patched=original
def replace_once(a,b):
    global patched
    if patched.count(a)!=1: raise RuntimeError("source mismatch: "+a[:70])
    patched=patched.replace(a,b)
replace_once("#include <io.h>\n", '#include <io.h>\n    #include "boom_read_pacer.h"\n')
insert='''// Local diagnostic opt-in. Covers llama_file Win32 synchronous reads only.
static uint64_t llama_boom_read_bps() {
    static const uint64_t rate = []() -> uint64_t {
        const char * s = std::getenv("LLAMA_BOOM_READ_BPS");
        if (!s || !*s) return 0;
        for (const char * p = s; *p; ++p) {
            if (*p < '0' || *p > '9') throw std::invalid_argument("invalid LLAMA_BOOM_READ_BPS");
        }
        char * end = nullptr;
        errno = 0;
        const auto v = std::strtoull(s, &end, 10);
        if (errno || *end || v > 1400000000ULL || (v && v < 1000000ULL)) {
            throw std::invalid_argument("LLAMA_BOOM_READ_BPS out of range");
        }
        return v;
    }();
    return rate;
}

static size_t llama_boom_read_chunk(size_t n, size_t alignment = 1) {
    if (!llama_boom_read_bps()) return n;
    if (!alignment || alignment > BoomReadPacer::chunk_max || n % alignment)
        throw std::invalid_argument("invalid paced read alignment");
    return std::min<size_t>(n, BoomReadPacer::chunk_max / alignment * alignment);
}

static BOOL llama_boom_read_file(HANDLE file, void * ptr, DWORD count, DWORD * got) {
    if (!llama_boom_read_bps()) return ReadFile(file, ptr, count, got, NULL);
    static BoomReadPacer pacer(llama_boom_read_bps());
    static std::mutex issue_mutex;
    // Serialize synchronous calls to preserve actual issue ordering, including when
    // a worker is descheduled after reserving a slot. No catch-up after slow reads.
    BOOL result;
    DWORD error;
    {
        std::lock_guard<std::mutex> guard(issue_mutex);
        pacer.before_read(count);
        result = ReadFile(file, ptr, count, got, NULL);
        error = GetLastError();
    }
    SetLastError(error);
    return result;
}

'''
replace_once("static std::string llama_format_win_err(DWORD err) {",insert+"static std::string llama_format_win_err(DWORD err) {")
replace_once("const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);","const DWORD to_read = (DWORD) llama_boom_read_chunk(std::min<size_t>(read_size - bytes_read, MAXDWORD));")
replace_once("BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,\n                                       to_read, &chunk_read, NULL);","BOOL result = llama_boom_read_file(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,\n                                       to_read, &chunk_read);")
replace_once("const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);","const size_t max_read_size = llama_boom_read_chunk((size_t) MAXDWORD & ~(alignment - 1), alignment);")
replace_once("BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,\n                                   to_read, &chunk_read, NULL);","BOOL result = llama_boom_read_file(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,\n                                   to_read, &chunk_read);")
(D/"llama-mmap.cpp").write_text(patched,encoding="utf-8",newline="\n")
shutil.copy2(P/"boom_read_pacer.h",D/"boom_read_pacer.h")
(D/"llama-mmap-local.patch").write_text("".join(difflib.unified_diff(original.splitlines(True),patched.splitlines(True),fromfile="a/src/llama-mmap.cpp",tofile="b/src/llama-mmap.cpp")),encoding="utf-8",newline="\n")
# Use exactly the translation units marked outside unity in the configured project.
ns={"x":"http://schemas.microsoft.com/developer/msbuild/2003"}
def project_objs(project, folder):
    root=ET.parse(project).getroot()
    names=[Path(e.attrib["Include"]).stem+".obj" for e in root.findall(".//x:ClCompile",ns)
           if "Include" in e.attrib and e.attrib.get("IncludeInUnityFile")!="true"]
    assert len(set(names))==len(names)
    assert names.count("llama-mmap.obj")==1
    paths=[folder/n for n in names]
    assert all(p.is_file() for p in paths)
    return paths
obj=project_objs(B/"src/llama.vcxproj",B/"src/llama.dir/Release")
# Re-use objects only if every input is stable during copying; retain full hashes.
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
objects={}
for p in obj:
    if p.name=="llama-mmap.obj":continue
    dest=D/"obj"/p.name
    shutil.copy2(p,dest)
    objects[p.name]=sha(dest)
    assert objects[p.name]==sha(p)
bins={}
for name in ["ggml-base.dll","ggml-cpu.dll","ggml-vulkan.dll","ggml.dll","llama-common.dll","llama-server-impl.dll","llama-server.exe","llama-cli-impl.dll","llama-cli.exe","mtmd.dll"]:
    p=B/"bin/Release"/name
    dest=D/"bin"/name
    shutil.copy2(p,dest);bins[name]=sha(dest);assert bins[name]==sha(p)
libs=[B/"ggml/src/Release/ggml.lib",B/"ggml/src/Release/ggml-cpu.lib",B/"ggml/src/ggml-vulkan/Release/ggml-vulkan.lib",B/"ggml/src/Release/ggml-base.lib"]
assert all(p.is_file() for p in libs)
includes=[S/"src",B/"src",S/"include",S/"ggml/include"]
defines=["WIN32","_WINDOWS","NDEBUG","LLAMA_BUILD","LLAMA_SHARED","_CRT_SECURE_NO_WARNINGS","GGML_USE_CPU","GGML_USE_VULKAN","GGML_SHARED","GGML_BACKEND_SHARED","llama_EXPORTS"]
compile_flags=["/nologo","/c","/EHsc","/std:c++17","/O2","/MD","/utf-8","/bigobj",*["/I"+str(p) for p in includes],*["/D"+v for v in defines],"/Fo"+str(D/"obj/llama-mmap.obj"),str(D/"llama-mmap.cpp")]
def rsp(name,args):
    (D/name).write_text("\n".join('"'+str(a)+'"' if " " in str(a) else str(a) for a in args)+"\n",encoding="utf-8")
rsp("compile.rsp",compile_flags)
rsp("link.rsp",["/nologo","/DLL","/MACHINE:X64","/SUBSYSTEM:CONSOLE","/VERSION:1.1","/OUT:"+str(D/"bin/llama.dll"),"/IMPLIB:"+str(D/"llama.lib"),*[str(D/"obj"/p.name) for p in obj],*map(str,libs),"kernel32.lib","user32.lib","gdi32.lib","winspool.lib","shell32.lib","ole32.lib","oleaut32.lib","uuid.lib","comdlg32.lib","advapi32.lib"])
report=dict(status="PREPARED_NOT_BUILT",source=str(src),source_sha256=sha(src),patched_sha256=sha(D/"llama-mmap.cpp"),objects=objects,copied_binaries=bins,object_count=len(obj),boundary="incremental diagnostic relink of existing local dirty runtime objects, not fresh canonical PR65 build; gguf metadata and mmap may bypass pacer")
(D/"build_manifest.json").write_text(json.dumps(report,indent=2))
print("prepared",len(obj),"objects",len(bins),"binaries")
