from setuptools import setup, find_packages
setup(
    name="f1tenth_lap_timer",
    version="0.1.0",
    description="Detect lap completions and record lap times from TUM trajectory files",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=["numpy", "matplotlib"],
    entry_points={"console_scripts": ["f1tenth_lap_timer=f1tenth_lap_timer.lap_timer:main"]},
)
