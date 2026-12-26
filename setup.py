"""Setuptools entry point: platform-tagged wheels for the native Rust core."""
from __future__ import annotations

from setuptools import setup
from setuptools.dist import Distribution

try:  # setuptools >= 70
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except Exception:  # pragma: no cover - older setuptools
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    """Mark the distribution as platform-specific (contains a native .so/.dll/.dylib)."""

    def has_ext_modules(self) -> bool:
        return True


class PlatformWheel(_bdist_wheel):
    """Build a py3-none-<platform> wheel: the C ABI library is Python-ABI independent."""

    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, plat = super().get_tag()
        return "py3", "none", plat


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": PlatformWheel})
