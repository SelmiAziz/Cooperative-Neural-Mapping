# Cooperative Neural Implicit Mapping with Hash Grids

**Sapienza University of Rome — Project 12, Variant A**

## Project Overview

Cooperative neural implicit mapping using multi-resolution hash grids
and distributed optimization (C-ADMM).

## Quick Start

The project supports both local execution and Google Colab.
The dataset is downloaded automatically.

## 1. Local Execution (Ubuntu)

### Requirements

- Python 3.10+
- Git
- Python venv
- Internet connection
- At least 13 GB of free storage for the dataset archive

### First Installation

Copy and paste the following command into your terminal:

```bash
git clone https://github.com/SelmiAziz/Cooperative-Neural-Mapping.git && cd Cooperative-Neural-Mapping && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e . && python main.py
```

### Run Again

From the repository directory:

```bash
source .venv/bin/activate && python main.py
```

### Update and Run

```bash
git pull && source .venv/bin/activate && pip install -r requirements.txt && pip install -e . && python main.py
```

## 2. Google Colab

Open [Google Colab](https://colab.research.google.com/),
create a new notebook and execute the following three cells.

### Cell 1 — Clone or Update Repository

```python
import os

%cd /content

if not os.path.exists("Cooperative-Neural-Mapping"):
    !git clone https://github.com/SelmiAziz/Cooperative-Neural-Mapping.git

%cd /content/Cooperative-Neural-Mapping
!git pull
```

### Cell 2 — Install Dependencies

```python
%pip install -r requirements.txt
%pip install -e .
```

### Cell 3 — Run Pipeline

```python
!python main.py
```

A GPU is not required for the current dataset preparation stage.

## 3. Dataset

The project uses the Replica dataset distributed by NICE-SLAM.

- Automatic download using gdown.
- Archive size: approximately 12.44 GB.
- No Google Drive mount required.
- No personal paths or credentials required for the public dataset link.
- Existing archives with the expected file size are reused.

The dataset is stored in:

```text
data/Replica.zip
```

If you already have the archive, place it in the data directory
before running the pipeline.

Access to the repository and dataset download link is required.

**Note:** Google Colab storage is temporary. A new runtime may
require downloading the dataset again.

## 4. Project Structure

```text
Cooperative-Neural-Mapping/
├── configs/
├── notebooks/
├── tests/
├── src/
│   └── neural_mapping/
│       ├── __init__.py
│       └── datasets/
│           ├── __init__.py
│           ├── download.py
│           └── replica.py
├── main.py
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## 5. Development Workflow

Before modifying the project:

```bash
git pull
```

After modifying the project, review and stage the intended files:

```bash
git status
```

```bash
git add src/ main.py requirements.txt README.md && git commit -m "Update project" && git push
```

## 6. Development Roadmap

- [x] Modular Python package
- [x] Automatic dataset downloader
- [x] Local and Colab execution pipeline
- [ ] Complete download validation
- [ ] Dataset extraction
- [ ] Replica dataset loader
- [ ] Multi-robot trajectory partitioning
- [ ] Ray generation
- [ ] Multi-resolution hash grid encoding
- [ ] Neural rendering
- [ ] Centralized mapping
- [ ] Independent robot mapping
- [ ] Cooperative C-ADMM mapping
- [ ] PSNR, SSIM and LPIPS evaluation
- [ ] Communication cost analysis

## 7. References

- Replica Dataset
- NICE-SLAM
- Instant-NGP
- DiNNO

## Project Status

Under active development.

## Local Setup — Step-by-Step Guide

### Step 1 — Clone the repository

```bash
git clone https://github.com/SelmiAziz/Cooperative-Neural-Mapping.git
cd Cooperative-Neural-Mapping
```

### Step 2 — Create the virtual environment

```bash
python3 -m venv .venv
```

### Step 3 — Activate the virtual environment

```bash
source .venv/bin/activate
```

The terminal should now display `(.venv)`.

### Step 4 — Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5 — Install project dependencies

```bash
pip install -r requirements.txt
```

### Step 6 — Install the project package

```bash
pip install -e .
```

### Step 7 — Run the pipeline

```bash
python main.py
```

The Replica dataset will be downloaded automatically if a complete
archive is not already available.

### Step 8 — Verify the dataset

```bash
ls -lh data/
```

Expected file: `Replica.zip` (approximately 12.44 GB).

### Step 9 — Deactivate the virtual environment

```bash
deactivate
```

## Run the Pipeline Again

From the repository directory:

```bash
source .venv/bin/activate && python main.py
```

## Update and Run the Pipeline

```bash
git pull && source .venv/bin/activate && pip install -r requirements.txt && pip install -e . && python main.py
```

## Complete Installation — Single Command

For new users who want to install and execute everything at once:

```bash
git clone https://github.com/SelmiAziz/Cooperative-Neural-Mapping.git && cd Cooperative-Neural-Mapping && python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip && pip install -r requirements.txt && pip install -e . && python main.py
```

