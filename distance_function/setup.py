from setuptools import setup, find_packages

setup(
    name="distance_model",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch", "torchvision", "transformers==4.55.0",
        "hydra-core==1.3.2", "omegaconf==2.3.0",
        "efficientnet-pytorch", "warmup-scheduler",
        "torchqmet", "vip",  # Installed from the submodules.
        "numpy", "numpy-quaternion", "pandas", "scipy>=1.10",
        "av<19", "imageio[ffmpeg]", "opencv-python", "pillow", "matplotlib",
        "tqdm", "tensorboard", "termcolor",
    ],
    extras_require={"wandb": ["wandb"]},
    python_requires=">=3.8",
)
