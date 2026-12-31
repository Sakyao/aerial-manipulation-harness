from setuptools import setup


setup(
    name="arc_x650",
    version="0.1.0",
    description="X650 simulated body references and observations for ARC",
    packages=["arc_x650"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/arc_x650"]),
        ("share/arc_x650", ["package.xml"]),
        ("share/arc_x650/launch", ["launch/bridge.launch.py"]),
    ],
    install_requires=["setuptools"],
    maintainer="Aerial Manipulation Harness",
    maintainer_email="maintainers@example.invalid",
    license="Proprietary",
    entry_points={"console_scripts": ["bridge = arc_x650.bridge:main"]},
)
