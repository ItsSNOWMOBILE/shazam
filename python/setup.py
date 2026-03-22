from setuptools import setup, find_packages

setup(
    name="shazam",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
    ],
    entry_points={
        "console_scripts": [
            "shazam=shazam.cli:main",
        ],
    },
    python_requires=">=3.10",
)
