import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def test_q4p20_cpu_reference_random_nonunit_padding(tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("C++ compiler unavailable")
    exe = tmp_path / "int4_ref"
    subprocess.run([
        cxx,
        "-std=c++17",
        "-O2",
        str(ROOT / "int4_q4p20_cpu_reference.cpp"),
        "-o",
        str(exe),
    ], check=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    assert out.count("PASS") == 5
    assert "FAIL" not in out


@pytest.mark.parametrize("shader", [
    "int4_q4p20_tiled.comp",
    "int4_q4_0_tiled.comp",
    "int4_q4p20_wave64_subgroup.comp",
])
def test_vulkan_shaders_compile(shader, tmp_path):
    glslang = shutil.which("glslangValidator")
    if not glslang:
        pytest.skip("glslangValidator unavailable")
    subprocess.run([
        glslang,
        "-V",
        "--target-env",
        "vulkan1.1",
        str(ROOT / "vulkan" / shader),
        "-o",
        str(tmp_path / (shader + ".spv")),
    ], check=True)


def test_tiled_shader_has_parallel_reduction_and_batch_reuse():
    src = (ROOT / "vulkan" / "int4_q4p20_tiled.comp").read_text()
    assert "local_size_x = 256" in src
    assert "lane_count" in src
    assert "partials[" in src
    assert "for (uint lane = 0u; lane < pc.batch; ++lane)" in src
    assert "byte_at(" not in src


def test_no_native_fp16_arithmetic_in_q4p20_shader():
    src = (ROOT / "vulkan" / "int4_q4p20_tiled.comp").read_text()
    assert "float scale" in src
    assert "float weight0" in src
    assert "f16" not in src.replace("fp16", "")
