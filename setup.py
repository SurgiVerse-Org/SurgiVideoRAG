from setuptools import setup, find_packages

setup(
    name="surgiverse",
    version="0.1.0",
    description="SurgiVideoRAG: Retrieval-Augmented Question Answering over Surgical Video",
    packages=find_packages(),
    python_requires=">=3.12",
    install_requires=[
        "numpy==2.5.4",
        "scikit-learn==1.9.0",
        "safetensors==0.8.0",
        "torch==2.11.0",
        "huggingface-hub==1.33.0",
    ],
)
