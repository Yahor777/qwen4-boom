"""Bundle the Windows Vulkan runtime, separate from GGUF weights."""
import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).parent


def package(binaries, source, compiler, target):
    files = [HERE / "run-rx570.cmd", HERE / "README.md", source / "LICENSE",
             binaries / "llama-server.exe", binaries / "llama-cli.exe", binaries / "llama-bench.exe"]
    files.extend(binaries.glob("*.dll"))
    files.extend(compiler / "bin" / name for name in ("libc++.dll", "libunwind.dll", "libwinpthread-1.dll"))
    names = set()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for file in files:
            if file.name not in names:
                archive.write(file, file.name)
                names.add(file.name)
        archive.write(compiler / "LICENSE.TXT", "LLVM-MinGW-LICENSE.TXT")
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Damaged archive")
    with target.open("rb") as stream:
        print(target, target.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("binaries", "source", "compiler", "target"):
        parser.add_argument(key, type=Path)
    package(**vars(parser.parse_args()))
