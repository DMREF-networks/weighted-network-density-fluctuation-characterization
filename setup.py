"""Compiles the two voro++ streaming extensions as part of a normal install
(``pip install .``).  Everything else about the package is in pyproject.toml.

A failed compile stops the install: without the extensions the package needs pyvoro,
which is an extra (``pip install '.[pyvoro]'``) and no longer installed by default.
To build against another voro++ source tree, use ``wndfc/streaming/setup.py`` instead.
"""
import sys
from pathlib import Path

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

STREAMING = Path("wndfc/streaming")
# the vendored voro++ trees, and the files in them that are programs or old variants
# rather than library sources (the same lists as wndfc/streaming/setup.py)
SOURCES_3D = (Path("wndfc/c_voro/src"), {"v_base_wl.cc", "cmd_line.cc", "voro++.cc"})
SOURCES_2D = (Path("wndfc/c_voro/2d/src"), {"v_base_wl_2d.cc", "cq_test.cc", "voro++_2d.cc",
                                            "container_2d_old.cc", "ctr_quad_2d.cc",
                                            "quad_march.cc", "v_connect.cc"})
FLAGS = ["/O2", "/std:c++14"] if sys.platform == "win32" else ["-O3", "-std=c++11", "-Wno-unused-result"]


def extension(name: str, tree: Path, skip: set) -> Extension:
    """One extension: its .pyx plus the voro++ library sources of ``tree``.  The 3D and
    the 2D tree define the same symbols, so each goes into its own module."""
    cc = sorted(p.as_posix() for p in tree.glob("*.cc") if p.name not in skip)
    return Extension(f"wndfc.streaming.{name}",
                     sources=[(STREAMING / f"{name}.pyx").as_posix()] + cc,
                     include_dirs=[tree.as_posix(), STREAMING.as_posix(), numpy.get_include()],
                     language="c++", extra_compile_args=FLAGS)


setup(ext_modules=cythonize([extension("_streaming", *SOURCES_3D),
                             extension("_streaming_2d", *SOURCES_2D)], language_level=3))
