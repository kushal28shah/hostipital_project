from setuptools import setup, find_packages  
from pathlib import Path

def get_requirements() -> list[str]:

    requirements_path = Path(__file__).with_name("requirements.txt")
    requirements = []

    for line in requirements_path.read_text(encoding="utf-8").splitlines():

        requirement = line.strip()

        if not requirement or requirement == "-e .":
            continue

        requirements.append(requirement)

    return requirements

setup(
    name="hospital-readmission-prediction",
    version="0.0.1",
    author="kushal",
    author_email="k28",
    packages=find_packages(),
    install_requires=get_requirements()
)
