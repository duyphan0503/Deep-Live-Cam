#!/usr/bin/env python3

import os
import sys
import ctypes
import glob

# Add the project root to PATH so bundled ffmpeg/ffprobe are found
project_root = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = project_root + os.pathsep + os.environ.get("PATH", "")

# Add NVIDIA runtime directories so onnxruntime-gpu can find CUDA/cuDNN libs
nvidia_roots = []

# Windows-style venv layout
nvidia_roots.append(os.path.join(project_root, "venv", "Lib", "site-packages", "nvidia"))
# Linux/macOS-style venv layout
nvidia_roots.append(os.path.join(project_root, "venv", "lib"))

for root in nvidia_roots:
    if not os.path.isdir(root):
        continue

    if root.endswith(os.path.join("venv", "lib")):
        py_dirs = [d for d in os.listdir(root) if d.startswith("python")]
        for py_dir in py_dirs:
            nvidia_dir = os.path.join(root, py_dir, "site-packages", "nvidia")
            if os.path.isdir(nvidia_dir):
                for pkg in os.listdir(nvidia_dir):
                    lib_dir = os.path.join(nvidia_dir, pkg, "lib")
                    bin_dir = os.path.join(nvidia_dir, pkg, "bin")
                    if os.path.isdir(lib_dir):
                        os.environ["LD_LIBRARY_PATH"] = lib_dir + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
                    if os.path.isdir(bin_dir):
                        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    else:
        nvidia_dir = root
        for pkg in os.listdir(nvidia_dir):
            bin_dir = os.path.join(nvidia_dir, pkg, "bin")
            if os.path.isdir(bin_dir):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")

# Ensure CUDA provider can resolve shared objects on Linux when libs are bundled in venv
if "LD_LIBRARY_PATH" in os.environ:
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([p for p in os.environ["LD_LIBRARY_PATH"].split(os.pathsep) if p])

# Also discover nvidia lib dirs via glob for Linux venv and append if missing
site_nvidia_libs = glob.glob(os.path.join(project_root, "venv", "lib", "python*", "site-packages", "nvidia", "*", "lib"))
if site_nvidia_libs:
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    for lib_dir in site_nvidia_libs:
        if lib_dir not in current_ld:
            current_ld = lib_dir + (os.pathsep + current_ld if current_ld else "")
    os.environ["LD_LIBRARY_PATH"] = current_ld

# Preload CUDA libs explicitly from venv absolute paths so ORT can dlopen providers reliably
if os.name != "nt":
    nvidia_lib_dirs = glob.glob(os.path.join(project_root, "venv", "lib", "python*", "site-packages", "nvidia", "*", "lib"))
    preload_order = (
        "libcudart.so.12",
        "libcublasLt.so.12",
        "libcublas.so.12",
        "libcufft.so.11",
        "libcurand.so.10",
        "libcudnn.so.9",
    )
    for lib_name in preload_order:
        loaded = False
        for lib_dir in nvidia_lib_dirs:
            lib_path = os.path.join(lib_dir, lib_name)
            if os.path.isfile(lib_path):
                try:
                    ctypes.CDLL(lib_path)
                    loaded = True
                    break
                except OSError:
                    continue
        if not loaded:
            try:
                ctypes.CDLL(lib_name)
            except OSError:
                pass

    # Load ORT CUDA provider once after dependencies are preloaded
    ort_cuda_provider = os.path.join(
        project_root,
        "venv",
        "lib",
        "python3.11",
        "site-packages",
        "onnxruntime",
        "capi",
        "libonnxruntime_providers_cuda.so",
    )
    if os.path.isfile(ort_cuda_provider):
        try:
            ctypes.CDLL(ort_cuda_provider)
        except OSError:
            pass

    # Fallback for different python minor versions
    if not os.path.isfile(ort_cuda_provider):
        matches = glob.glob(os.path.join(project_root, "venv", "lib", "python*", "site-packages", "onnxruntime", "capi", "libonnxruntime_providers_cuda.so"))
        for provider_path in matches:
            try:
                ctypes.CDLL(provider_path)
                break
            except OSError:
                continue

    del nvidia_lib_dirs
    del preload_order
    if 'matches' in locals():
        del matches
    if 'provider_path' in locals():
        del provider_path
    del ort_cuda_provider

    # Optional: keep references tidy
    if 'lib_dir' in locals():
        del lib_dir
    if 'lib_path' in locals():
        del lib_path
    if 'loaded' in locals():
        del loaded
    del lib_name

    # Trigger garbage collection of temp names only (not required for behavior)

# Deduplicate PATH entries
os.environ["PATH"] = os.pathsep.join(dict.fromkeys(p for p in os.environ.get("PATH", "").split(os.pathsep) if p))

if "LD_LIBRARY_PATH" in os.environ:
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(p for p in os.environ["LD_LIBRARY_PATH"].split(os.pathsep) if p))

# Import the tkinter fix to patch the ScreenChanged error
import tkinter_fix

from modules import core

if __name__ == '__main__':
    core.run()
