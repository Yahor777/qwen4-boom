"""Pinned, offline-intended CMake configure gate only. No build, install or server.
--audit only reads metadata/digests; --configure separately requires approvals.
Uses local Windows VS discovery; settings are confined to the child environment.
"""
import argparse, ctypes as C, hashlib, json, os, re, shutil, subprocess
import sys, threading, time, types
from pathlib import Path
from types import SimpleNamespace
HERE = Path(__file__).absolute().parent
BASE = Path("E:/qwen4-boom-assistant/rx570-guarded-20261214")
SRC = HERE / "source-only-v134/tree"
RUN = HERE / "configure-gated-v134"
BIN = RUN / "bin"
VS = Path("C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools")
MSC = VS / "VC/Tools/MSVC/14.43.34808/bin/Hostx64/x64"
MSB = VS / "MSBuild/Current/Bin"
SDK = "10.0.26100.0"
KIT = Path("C:/Program Files (x86)/Windows Kits/10")
KTOOLS = KIT / "bin" / SDK / "x64"
VK = Path("C:/VulkanSDK/1.4.363.0")
SPI = VK / "Lib/cmake/SPIRV-Headers"
WIN = Path("C:/Windows")
SYS = WIN / "System32"
GIT = Path("C:/Program Files/Git/mingw64/bin/git.exe")
CMAKE_TAIL = Path("AppData/Local/Microsoft/WinGet/Packages/"
                  "Kitware.CMake_Microsoft.Winget.Source_8wekyb3d8bbwe/"
                  "cmake-4.4.4-windows-x86_64/bin/cmake.exe")
CMAKE_SHA = "3a329667300846abc8dffccbdcb1c8c2d4a6cebe342d499181825205ea8c766c"
MAP_SHA = "31c3dad487cd9aa0d142c8ee015babf8c8a0afb77c9a175569ec0f286b12a008"
SOURCE_SHA = "2ed6bdd1721237d7e5a7948524107517c43a42823638333e8ab11a63aecc72eb"
MIRROR_SHA = "cf12f86fe0356a45ba35dd23dad280c7b244d967292b88a947f2b53f0af212ed"
STAGER = HERE / "v134_offline_mirror.py"
STAGE_SHA = "7bcc25ae2cc9dba170bd1f3276ca4c2b57032efa4301734a283d7e1946007ddf"
METER_SHA = "39f385a2c29beb99ca94c89fd129a1017f8fb7a5d138c9a1696ce62ba8c5247e"
RSP_SHA = "d34f5591f30cd059359b74653a6e45eaca4dc01418546fe372a71fed977c59cb"
TOOLS = {
    GIT:"cab4c4eea1d869cf9f7be73868dc9a90ad2df1b1b673e5f8c8714a576c25ea96",
    MSB/"amd64/MSBuild.exe":"80de78e2b5e999a6b4d84cd24ca5098687e4de7f582f2415679c906934499ed6",
    MSB/"MSBuild.exe":"4d38352569474e4dc25fe58af78c0c047d98ec0b32835675766de95649af68c2",
    MSC/"cl.exe":"9beec04038c74406e4c055593edc07ddda7b166272d77cbf85507d5a6be29ff0",
    MSC/"link.exe":"dfdc692e2837fc67f0da929f1b3330a55ed723b009157a6a604da643a824ccd1",
    KTOOLS/"rc.exe":"9ffb582413c5fe5b778f118fb6c21c22bd35a3e3545f0d07855f5ee70755802b",
    KTOOLS/"mt.exe":"55a26d9923ad612f82132d436d3363701a085bf972c6e4f1aeaf063fabbfd3b6",
    VK/"Bin/glslc.exe":"644fe20877b3f54bc8ec7b421632db56f04555f3251bd053919d87e157ad856f",
    VK/"Bin/glslangValidator.exe":"ed87aea16947b16e5d235f9c75c3275df29cdfa6ef4f44e4d65a0e0c6d6c38af",
    VK/"Lib/vulkan-1.lib":"02caa31b8665a79f327cbfe97286fd7d0017c0b1f9b39eb78687b7a509de52b3",
    SPI/"SPIRV-HeadersConfig.cmake":"c755db6807cfdfc6a18ee988cd437f6c2ce8338a79b7e42539b0d658cd3ea97b",
    SPI/"SPIRV-HeadersConfigVersion.cmake":"dbc15a33f63b54a6383f526485aaee7a9f3c1aef84692b9a54f0b0837a2cb197",
}
G=1<<30
CAP=1_400_000_000
JOB_CAP=5*G//4
ACTIVE=16
SPAN=90.
RSP_FILES=(MSB/"MSBuild.rsp",MSB/"amd64/MSBuild.rsp")
BLOCK_ENV=("Directory.Build.props","Directory.Build.targets","Directory.Build.rsp",
           "Directory.Solution.props","Directory.Solution.targets","Directory.Packages.props",
           "MSBuild.rsp","CMakeUserPresets.json","vcpkg.json")
OFF=("LLAMA_BUILD_UI","LLAMA_USE_PREBUILT_UI","LLAMA_BUILD_APP","LLAMA_BUILD_EXAMPLES",
     "LLAMA_BUILD_TESTS","LLAMA_CONNECT","LLAMA_OPENSSL","LLAMA_SUBPROCESS",
     "LLAMA_USE_SYSTEM_GGML","LLAMA_LLGUIDANCE","LLAMA_BUILD_BORINGSSL","LLAMA_BUILD_LIBRESSL",
     "GGML_BLAS","GGML_NATIVE","GGML_CUDA","GGML_OPENCL","GGML_OPENCL_ADRENO_BIN_KERNELS_FETCH",
     "GGML_OPENMP_FETCH","GGML_CCACHE","GGML_BACKEND_DL","GGML_RPC","GGML_SYCL",
     "CMAKE_FIND_USE_PACKAGE_REGISTRY","CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY")
ON=("LLAMA_BUILD_SERVER","LLAMA_BUILD_COMMON","LLAMA_BUILD_TOOLS","GGML_VULKAN","GGML_CPU",
    "GGML_AVX2","GGML_BMI2","BUILD_SHARED_LIBS","FETCHCONTENT_FULLY_DISCONNECTED",
    "FETCHCONTENT_UPDATES_DISCONNECTED","CMAKE_EXPORT_NO_PACKAGE_REGISTRY")


def need(ok,why):
    if not ok:
        raise RuntimeError(why)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def sf(path,isdir=False):
    import stat
    need(path.is_absolute() and ".." not in path.parts,"unsafe path")
    if os.name=="nt":
        need(path.drive.upper() in ("C:","E:") and
             C.windll.kernel32.GetDriveTypeW(C.c_wchar_p(path.anchor))==3,"wrong drive")
    for p in list(reversed(path.parents))+[path]:
        st=p.lstat()
        wanted=stat.S_ISDIR if isdir or p!=path else stat.S_ISREG
        need(wanted(st.st_mode) and not getattr(st,"st_file_attributes",0)&0x400,"unsafe path type")
    return st.st_size


def raw(path,maximum):
    n=sf(path)
    need(0<n<=maximum,"file size")
    with path.open("rb") as f:
        b=f.read(n+1)
    need(len(b)==n,"file changed")
    return b


def check_sha(path,pin):
    n=sf(path)
    need(0<n<=128<<20,"unexpected tool length")
    z=hashlib.sha256()
    with path.open("rb") as f:
        while n:
            start=time.perf_counter()
            part=f.read(min(n,512*1024))
            need(part,"short read")
            z.update(part);n-=len(part)
            time.sleep(max(0,len(part)/(96<<20)-(time.perf_counter()-start)))
        need(not f.read(1) and z.hexdigest()==pin,"tool digest "+path.name)


def checked_module(path,pin):
    b=raw(path,128<<10)
    need(digest(b)==pin,"unapproved helper "+path.name)
    mod=types.ModuleType("reviewed_"+path.stem)
    mod.__file__=str(path)
    exec(compile(b,str(path),"exec"),mod.__dict__)
    return mod


def no_response_args(data):
    if data.startswith((b"\xff\xfe",b"\xfe\xff")):
        text=data.decode("utf-16","strict")
    else:
        text=data.decode("utf-8-sig","strict")
    need("\0" not in text and "\ufeff" not in text,"unexpected rsp encoding")
    for line in text.splitlines():
        need(not line.strip(" \t") or line.lstrip(" \t").startswith("#"),"active MSBuild.rsp")


def source_receipts():
    src=raw(HERE/"source-only-v134/verified-source.json",128*1024)
    mr=raw(HERE/"offline-packs-v134/verified-mirror.json",64*1024)
    need(digest(src)==SOURCE_SHA and digest(mr)==MIRROR_SHA,"receipt mismatch")
    r=json.loads(src)
    need(r["output_map_sha256"]==MAP_SHA and r["script"]==STAGE_SHA and
         r["mirror_receipt_sha256"]==MIRROR_SHA and len(r["changed"])==64 and
         r["build"] is False and r["runtime"] is False,"not source-only")
    return r


def no_ancestors():
    for path in [SRC,*SRC.parents]:
        sf(path,True)
        for name in BLOCK_ENV:
            need(not os.path.lexists(path/name),"ancestor "+name)
    need(not os.path.lexists(RUN),"new configure directory required")


def check_toolset(cmake):
    if os.name=='nt':
        need(Path(*cmake.parts[:2])==Path("C:/Users")
             and cmake==Path(*cmake.parts[:3])/CMAKE_TAIL,"wrong CMake location")
    for t,pin in [(cmake,CMAKE_SHA),*TOOLS.items()]:
        check_sha(t,pin)
    for p in RSP_FILES:
        b=raw(p,4096)
        need(len(b)==732 and digest(b)==RSP_SHA,"MSBuild.rsp changed")
        no_response_args(b)
    need({p.name for p in SPI.iterdir() if p.suffix.lower()==".cmake"}==
         {"SPIRV-HeadersConfig.cmake","SPIRV-HeadersConfigVersion.cmake"},"SPIRV package changed")
    for p in (KIT/"Include"/SDK/"um/Windows.h",KIT/"Include"/SDK/"um/Psapi.h",
              KIT/"Lib"/SDK/"um/x64/Psapi.Lib",KIT/"Lib"/SDK/"um/x64/kernel32.lib",
              KIT/"Lib"/SDK/"ucrt/x64/ucrt.lib",VK/"Include/vulkan/vulkan.h",
              VK/"Include/spirv/unified1/spirv.hpp"):
        need(sf(p)>0,"missing SDK component")
    for d in (VS/"VC/Tools/MSVC/14.43.34808/include",VS/"VC/Tools/MSVC/14.43.34808/lib/x64",
              VK/"Include",SYS,WIN):
        sf(d,True)


def audit(cmake):
    need(os.name=="nt" and C.sizeof(C.c_void_p)==8 and sys.version_info>=(3,11)
         and sys.flags.isolated and sys.flags.dont_write_bytecode,"x64 Windows Python -I -B required")
    need(HERE.parent==BASE and re.fullmatch(r"[a-zA-Z0-9_-]+",HERE.name),"diagnostic location")
    no_ancestors()
    need(shutil.disk_usage(HERE).free>40*G,"low disk space")
    check_sha(STAGER,STAGE_SHA)
    check_sha(BASE/"disk_meter_zip.py",METER_SHA)
    r=source_receipts()
    for name,(_,size,sha) in r["changed"].items():
        need(sf(SRC/name)==size,"source size")
        check_sha(SRC/name,sha)
    check_toolset(cmake)
    return r


def exact_source():
    # Only for separately authorized configure, after the read-only audit.
    m=checked_module(STAGER,STAGE_SHA)
    known=json.loads(raw(m.MSTATE,64*1024))["private_pack_sha256"]
    need(m.check_mirror(True)==known,"offline mirror drift")
    index=m.catalog(SimpleNamespace(objects=m.MIRROR,git=GIT))
    spec={k:tuple(v) for k,v in source_receipts()["changed"].items()}
    need(m.validate(index,spec)==MAP_SHA,"source tree changed")


def options(cmake):
    keys={"CMAKE_GENERATOR_INSTANCE":VS.as_posix(),"CMAKE_SYSTEM_VERSION":SDK,
          "CMAKE_CONFIGURATION_TYPES":"Release","CMAKE_TRY_COMPILE_CONFIGURATION":"Release",
          "CMAKE_BUILD_TYPE":"Release",
          "GIT_EXECUTABLE":GIT.as_posix(),"GIT_EXE":GIT.as_posix(),
          "Vulkan_LIBRARY":(VK/"Lib/vulkan-1.lib").as_posix(),
          "Vulkan_INCLUDE_DIR":(VK/"Include").as_posix(),
          "Vulkan_GLSLC_EXECUTABLE":(VK/"Bin/glslc.exe").as_posix(),
          "Vulkan_GLSLANG_VALIDATOR_EXECUTABLE":(VK/"Bin/glslangValidator.exe").as_posix(),
          "SPIRV-Headers_DIR":SPI.as_posix(),
          "CMAKE_VS_GLOBALS":"VcpkgEnabled=false;VcpkgEnableManifest=false;ImportDirectoryBuildProps=false;ImportDirectoryBuildTargets=false;UseMultiToolTask=false;CL_MPCount=1"}
    keys.update(dict.fromkeys(OFF,"OFF"))
    keys.update(dict.fromkeys(ON,"ON"))
    cmd=[str(cmake),"-S",str(SRC),"-B",str(BIN),"-G","Visual Studio 17 2022",
         "-A","x64,version="+SDK,"-T","v143,host=x64,version=14.43.34808"]
    return cmd+["-D"+k+"="+v for k,v in keys.items()]


def environment(cmake):
    user=RUN/"isolated-user"
    tmp=RUN/"temp"
    return {"SystemRoot":str(WIN),"windir":str(WIN),"SystemDrive":"C:",
            "ComSpec":str(SYS/"cmd.exe"),"ProgramFiles":"C:\\Program Files",
            "ProgramFiles(x86)":"C:\\Program Files (x86)","ProgramW6432":"C:\\Program Files",
            "ProgramData":"C:\\ProgramData","PROCESSOR_ARCHITECTURE":"AMD64",
            "Path":os.pathsep.join(map(str,(SYS,WIN,cmake.parent,MSC,KTOOLS,MSB/"amd64",VK/"Bin",GIT.parent))),
            "PATHEXT":".COM;.EXE;.BAT;.CMD","TEMP":str(tmp),"TMP":str(tmp),
            "HOME":str(user),"USERPROFILE":str(user),"LOCALAPPDATA":str(user/"Local"),
            "APPDATA":str(user/"Roaming"),"VULKAN_SDK":str(VK),"VSLANG":"1033",
            "GIT_ALLOW_PROTOCOL":"","GIT_CONFIG_NOSYSTEM":"1","GIT_CONFIG_GLOBAL":os.devnull,
            "GIT_ATTR_NOSYSTEM":"1","GIT_CEILING_DIRECTORIES":str(HERE),
            "GIT_TERMINAL_PROMPT":"0","GIT_OPTIONAL_LOCKS":"0","GIT_NO_LAZY_FETCH":"1",
            "CMAKE_BUILD_PARALLEL_LEVEL":"1","MSBUILDDISABLENODEREUSE":"1","_CL_":"/MP1",
            "CL_MPCount":"1","UseMultiToolTask":"false","UseSharedCompilation":"false",
            "VcpkgEnabled":"false","VcpkgEnableManifest":"false",
            "ImportDirectoryBuildProps":"false","ImportDirectoryBuildTargets":"false",
            "MSBuildEnableWorkloadResolver":"false","VSCMD_SKIP_SENDTELEMETRY":"1",
            "DOTNET_CLI_TELEMETRY_OPTOUT":"1","DOTNET_SKIP_FIRST_TIME_EXPERIENCE":"1",
            "DOTNET_NOLOGO":"1","NUGET_XMLDOC_MODE":"skip","RestorePackages":"false"}


def main():
    parser=argparse.ArgumentParser(description="Pinned configure-only input audit; no native tools",
                                   allow_abbrev=False)
    parser.add_argument("--audit",action="store_true",required=True)
    parser.add_argument("--cmake",type=Path,required=True)
    args=parser.parse_args()
    try:
        audit(args.cmake)
        print(json.dumps({"result":"CONFIGURE_INPUTS_ONLY","script_sha256":digest(raw(Path(__file__).absolute(),128*1024)),
                          "source_receipt":SOURCE_SHA,"pins_checked":len(TOOLS)+1,"rsp_checked":2,
                          "changed_files_checked":64,"all_source_files_rehashed":False,
                          "native_tools_invoked":False,"build":False,"release":False}))
        return 0
    except Exception as e:
        print(json.dumps({"result":"BLOCKED","reason":str(e) if type(e) is RuntimeError else type(e).__name__}))
        return 1


if __name__=="__main__":
    sys.exit(main())
