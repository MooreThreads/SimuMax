"""Build SimuMax from a source checkout or an exported release tree."""
from pathlib import Path
from runpy import run_path

from setuptools import find_packages, setup

ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"


setup(
    name='simumax',
    version=run_path(str(ROOT / "simumax/version.py"))["__version__"],
    url="https://github.com/MooreThreads/SimuMax",
    description="SimuMax: a static analytical model for LLM distributed training",
    long_description=README.read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    author='MT AI Team',
    author_email='yutian.rong@mthreads.com',
    packages=find_packages(include=["simumax", "simumax.*"]) + ["simumax.configs"],
    package_dir={"simumax.configs": "configs"},
    package_data={"simumax.configs": ["models/*.json", "strategy/*.json", "system/*.json"]},
    install_requires=["matplotlib", "pandas", "sympy", "tabulate", "tqdm"],
)
