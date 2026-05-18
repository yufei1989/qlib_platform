from setuptools import setup, find_packages

setup(
    name="qlib_factor_platform",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.28.0",
        "pandas>=1.5.0",
        "numpy>=1.24.0",
        "pydantic>=2.0.0,<3.0.0",
        "pydantic-settings>=2.0.0,<3.0.0"
    ],
    dependency_links=[
        "git+https://github.com/microsoft/qlib.git#egg=qlib"
    ],
    python_requires=">=3.8",
    package_data={
        'qlib_factor_platform': ['**/*.py'],
    },
)
