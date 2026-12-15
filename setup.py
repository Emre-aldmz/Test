import setuptools

setuptools.setup(
    name="shelfguard",
    version="0.0.1",
    author="DigiNova",
    author_email='info@diginova.com.tr',
    description="ShelfGuard-VLM: two-stage (pose + VLM) shoplifting detection capsule",
    url='https://github.com/novavision-ai/package',
    license='MIT',
    install_requires=['sdk', 'numpy', 'opencv-python-headless', 'requests', 'torch', 'transformers'],

    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],

    packages=[
        'novavision.package',
        'novavision.package.executors',
        'novavision.package.models',
        'novavision.package.utils',
    ],
    package_dir={'novavision.package': 'src'},
    python_requires=">=3.6"
)