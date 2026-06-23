
# Data Preparation Pipeline for Binary Segmentation


![Domain](https://img.shields.io/badge/Domain-Medical%20Image%20Segmentation-red?style=for-the-badge)
![Pipeline](https://img.shields.io/badge/Pipeline-Data%20Engineering-blue?style=for-the-badge)
![Framework](https://img.shields.io/badge/Config-Hydra-green?style=for-the-badge)
![Container](https://img.shields.io/badge/Container-Docker-black?style=for-the-badge)

---

## 📌 Overview

This project implements a **modular and reproducible data pipeline** for **binary image segmentation datasets**.
It supports data preprocessing and cleaning, train/validation/test splitting and metadata generation.

### Features
- ✅ Modular pipeline steps
- ✅ Hydra-based configuration
- ✅ Deterministic preprocessing
- ✅ Dockerized execution
- ✅ Clean and extensible structure

### Supported datasets:
- ✅ [Breast Ultrasound Images Dataset (Dataset BUSI)](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset)
- ✅ [KVASIR](https://datasets.simula.no/kvasir/)

---

## 🧱 Pipeline Structure

The pipeline consists of the following stages:
- Dataset Setup
  - Decompress datasets
  - Organize raw files into structured directories, `<dataset>/images` - `<dataset>/masks`
  - Generate initial logs:
    - number of images
    - number of masks
    - class information
- Preprocessing
  - Pair images and masks
  - Handle missing masks (optional zero-mask generation)
  - Resize images and masks 
- Data Splitting
  - Split dataset into:
    - train
    - validation
    - test
- Metadata Generation
  - Compute dataset statistics:
    - mean
    - standard deviation
  - Export `metadata.json`

---

## 📁 Project Structure

``` markdown
data_pipeline/
│
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml      
│
├── configs/                    
│   ├── config.yaml             
│   └── dataset/                # Configs by dataset
│
├── data/
│   ├── raw/                    # Raw compressed data
│   └── processed/              # Output processed data
│
├── src/
│   ├── dataset_setup/          
│   ├── preprocess/             
│   ├── split/
│   ├── metadata/
│   ├── utils/
│   └── pipeline/               # Pipeline runner
│       └── run.py
│
├── runs/                       # Hydra logging
│
├── .gitignore
├── pyproject.toml
├── README.md
└── LICENSE
```

## 🚀 Quickstart

Clone repository
```
git clone https://github.com/jg-esparza/data_pipeline.git
cd data_pipeline
```
### 🐳 Docker Usage
The project is fully containerized for reproducibility.

#### 🔹 Build the container

```
docker compose build
```
#### 🔹 Run the pipeline
```
docker compose run pipeline python -m src.pipeline.run
```

#### 🔹 Optional: interactive shell
```
docker compose run pipeline bash
```

### 📊 Example Output
Final dataset structure:
``` markdown
data/
└── processed/
│   └── <dataset>/
│   │   ├── metadata.json
│   │   ├── logs/
│   │   ├── train/
│   │   │   ├── images
│   │   │   └── masks
│   │   ├── val/
│   │   │   ├── images
│   │   │   └── masks
│   │   └── test/
│   │   │   ├── images
│   │   │   └── masks
```
 
## 🎓 Acknowledgements

- [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863)
- [KVASIR: A Multi-Class Image Dataset for Computer Aided Gastrointestinal Disease Detection](https://doi.org/10.1145/3083187.3083212)

Special thanks to the authors for making their research and public resources available.