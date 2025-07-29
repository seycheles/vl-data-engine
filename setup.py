from setuptools import setup, find_packages

setup(
    name="vl-data-engine",
    version="0.3.1",
    author="Sichen Ye",
    description="Composable curation pipeline for vision-language training datasets",
    url="https://github.com/seycheles/vl-data-engine",
    packages=find_packages(),
    python_requires=">=3.8",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
    ],
)
