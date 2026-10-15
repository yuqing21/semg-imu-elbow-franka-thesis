from glob import glob
from setuptools import find_packages, setup

setup(
    name="semg_franka_sim",
    version="0.1.0",
    packages=find_packages(exclude=["tests"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/semg_franka_sim"]),
        ("share/semg_franka_sim", ["package.xml", "README.md"]),
        ("share/semg_franka_sim/config", glob("config/*.yaml")),
        ("share/semg_franka_sim/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="Project maintainer",
    maintainer_email="maintainer@example.invalid",
    description="Read-only by default, opt-in seven-axis simulation mapping.",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "semg_pipeline = semg_franka_sim.node:main",
        "semg_jsonl_source = semg_franka_sim.replay_node:main",
        "semg_offline_check = semg_franka_sim.offline:main",
    ]},
)
