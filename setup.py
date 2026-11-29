from setuptools import setup, find_packages

setup(
    name="neuron_asd",
    version="1.0.0",
    description="Open platform for hypothesis-generating, in-silico exploration of receptor modulations relative to a TD EEG reference in autism",
    author="Alvarado, Cardozo-Urdaneta, Lossada, Quintero, Delgado, González-Paz",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "mne",
        "fooof",
        "numba",
        "h5py",
    ],
    include_package_data=True,
)
