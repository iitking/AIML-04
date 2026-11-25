import os
from glob import glob
from setuptools import setup

package_name = "autonomous_perception"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]) if os.path.exists("resource/" + package_name) else ("share/" + package_name, []),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Developer",
    maintainer_email="dev@example.com",
    description="Autonomous Driving Perception Stack for CARLA Simulator",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "perception_node = ros2_bridge.ros2_perception_node:main",
        ],
    },
)
