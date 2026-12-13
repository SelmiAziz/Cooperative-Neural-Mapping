# Cooperative Neural Implicit Mapping with Hash Grids

**Sapienza University of Rome — Project 12**

## Local Execution (Ubuntu)

### Requirements

- Python 3.10+
- Git
- Python venv
- Internet connection
- At least 13 GB of free storage for the dataset archive

### 1. Clone the repository

```bash
git clone https://github.com/SelmiAziz/Cooperative-Neural-Mapping.git
cd Cooperative-Neural-Mapping
```

### 2. Create and activate the virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

### 4. Run the pipeline

```bash
python main.py
```

The Replica dataset is automatically downloaded into `data/Replica.zip`.
If the complete archive is already available, the download is skipped.

### Quick Start — Single Command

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

## Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/10igSPIqcfupqe2QXMBFrg7gbA4KGekGl)

The Colab notebook retrieves the source code directly from this GitHub
repository, installs the required dependencies and executes the same
pipeline used for local execution.

Open the notebook and run all cells.

No manual dataset download, Google Drive mount or source code
modification is required.

## tinycudann installation
If you use newer python/torch official installation method is broken and i needed to patch it.
### on colab:
```
!gdown https://drive.google.com/uc?id=1rKdFFZdvjzwxPweHXL2gqqZH-2F0JZbU
```
and then:
```
!pip install tinycudann-2.0-cp313-cp313-linux_x86_64.whl
```
### on local machine: use this crazy, claude generated script inside your env
```bash
./scripts/build_torch_wheel.sh
```

