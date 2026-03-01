# -*- coding: utf-8 -*-
from setuptools import find_packages, setup

setup(
    name='wbia_hybrid',
    version='0.1.0',
    description='Hybrid MiewID + LightGlue re-identification plugin for Wildbook IA',
    packages=find_packages(),
    install_requires=[
        'numpy',
        'torch',
        'tqdm',
        # Requires wbia-plugin-miew-id and wbia-plugin-lightglue to be installed
    ],
    python_requires='>=3.8',
)
