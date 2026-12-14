"""Build the optional Cython crop and flip helpers when Cython is installed."""

from __future__ import annotations

from setuptools import Extension, setup

ext_modules = []
try:
    import numpy as np
    from Cython.Build import cythonize

    ext_modules = cythonize(
        [
            Extension(
                "godepthv2.cy_views",
                ["src/godepthv2/cy_views.pyx"],
                include_dirs=[np.get_include()],
            )
        ],
        compiler_directives={"language_level": "3"},
    )
except ImportError:
    ext_modules = []

setup(ext_modules=ext_modules, package_dir={"": "src"})
