"""Apply the FP32 BK32 change to a local b13368 tree and build with LLVM-MinGW."""
import argparse
import os
from pathlib import Path
import subprocess


def replace(path, old, new):
    source = path.read_text(encoding="utf-8")
    if new in source:
        return
    if source.count(old) != 1:
        raise ValueError(f"Unexpected b13368 source in {path}: {old}")
    path.write_text(source.replace(old, new), encoding="utf-8", newline="\n")


def patch(source):
    vulkan = source / "ggml/src/ggml-vulkan"
    replace(vulkan / "vulkan-shaders/lightning_indexer.comp", "#define BK        64",
            "#ifdef FLOAT16\n#define BK        64\n#else\n#define BK        32\n#endif")
    host = vulkan / "ggml-vulkan.cpp"
    replace(host, "const uint32_t head_size = 128;\n    const uint32_t BK = 64;",
            "const uint32_t head_size = 128;\n    const uint32_t BK = device->fp16 ? 64 : 32;")
    replace(host, "one workgroup per tile of 64 keys and 8 tokens, see lightning_indexer.comp\n"
            "    const uint32_t n_tiles_kv = CEIL_DIV(n_kv, 64);",
            "match BK in lightning_indexer.comp\n"
            "    const uint32_t bk = ctx->device->fp16 ? 64 : 32;\n"
            "    const uint32_t n_tiles_kv = CEIL_DIV(n_kv, bk);")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--cmake-bin", type=Path)
    args = parser.parse_args()
    patch(args.source)
    build = args.source.parent / "bk32"
    os.environ["VULKAN_SDK"] = str(args.sdk.resolve())
    os.environ["PATH"] = os.pathsep.join([str(args.compiler.resolve() / "bin"),
                                         str(args.sdk.resolve() / "Bin"), os.environ["PATH"]])
    os.environ.update(CC="clang", CXX="clang++")
    if args.cmake_bin:
        os.environ["PATH"] = str(args.cmake_bin.resolve()) + os.pathsep + os.environ["PATH"]
    subprocess.run(["cmake", "--fresh", "-S", args.source, "-B", build, "-G", "Ninja",
                    "-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00",
                    "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON",
                    "-DGGML_VULKAN=ON", "-DGGML_OPENMP=OFF", "-DLLAMA_OPENSSL=OFF",
                    "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON"], check=True)
    subprocess.run(["cmake", "--build", build, "-j", "12", "--target", "llama-server",
                    "llama-cli", "llama-bench", "test-backend-ops"], check=True)
