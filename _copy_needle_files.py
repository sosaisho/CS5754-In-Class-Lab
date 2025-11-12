import sys
import os
import shutil

if __name__ == "__main__":
    needle_dir = sys.argv[1]
    required_files = [
        # "python/needle/__init__.py",
        "python/needle/autograd.py",
        "python/needle/device.py",
        "python/needle/nd_backend.py",
        "python/needle/numpy_backend.py",
        "python/needle/ops.py",
        "python/needle/backend_ndarray/__init__.py",
        "python/needle/backend_ndarray/ndarray_backend_numpy.py",
        "python/needle/backend_ndarray/ndarray.py",
        "src/ndarray_backend_cpu.cc",
        "src/ndarray_backend_cuda.cu",
        ".gitignore",
        # "CMakeLists.txt",
        "Makefile",
        ".clang-format"
    ]
    for f in required_files:
        print(f'Copying {f}')
        dst = os.path.dirname(f)
        src = os.path.join(needle_dir, f)
        if len(dst) == 0:
            dst = '.'
        if dst != '.' and not os.path.exists(dst):
            os.makedirs(dst)
        shutil.copy(src, dst)
