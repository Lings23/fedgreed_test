# FedGreed: A Byzantine-Robust Loss-Based Aggregation Method for Federated Learning

## 📝 Overview

This repository contains the official implementation of our paper:

**Authors**: Emmanouil Kritharakis, Dusan Jakovetic, Antonios Makris, and Konstantinos Tserpes   
**Conference**: 3rd IEEE International Conference on Federated Learning Technologies & Applications @ FLTA (2025)  
**Paper**: [FedGreed: A Byzantine-Robust Loss-Based Aggregation Method for Federated Learning](https://arxiv.org/abs/2508.18060) <br>
**Citation**:
```bibtex
@misc{kritharakis2025fedgreedbyzantinerobustlossbasedaggregation,
      title={FedGreed: A Byzantine-Robust Loss-Based Aggregation Method for Federated Learning}, 
      author={Emmanouil Kritharakis and Antonios Makris and Dusan Jakovetic and Konstantinos Tserpes},
      year={2025},
      eprint={2508.18060},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2508.18060}, 
}
```

### 🔍 Abstract
> Federated Learning (FL) enables collaborative model training across multiple clients while preserving data privacy by keeping local datasets on-device. In this work, we address FL settings where
clients may behave adversarially, exhibiting Byzantine attacks, while the central server is trusted and equipped with a reference dataset. We propose FedGreed, a resilient aggregation strategy for 
federated learning that does not require any assumptions about the fraction of adversarial participants. FedGreed orders clients’ local model updates based on their loss metrics evaluated against a
trusted dataset on the server and greedily selects a subset of clients whose models exhibit the minimal evaluation loss. Unlike many existing approaches, our method is designed to operate reliably 
under heterogeneous (non-IID) data distributions, which are prevalent in real-world deployments. FedGreed exhibits convergence guarantees and bounded optimality gaps under strong adversarial behavior.
Experimental evaluations on MNIST, FMNIST, and CIFAR-10 demonstrate that our method significantly outperforms standard and robust federated learning baselines, such as Mean, Trimmed Mean, Median, 
Krum, and Multi-Krum, in the majority of adversarial scenarios considered, including label flipping and Gaussian noise injection attacks. All experiments were conducted using the Flower federated 
learning framework.

## 🗂️ Project Structure

```bash
.
├── src/                # Core Flower code
│   ├── strategies/     # Flower server strategies (FedGreed (ours), Mean, Trimmed Mean, Median, Krum, Multi Krum) 
├── configs/            # Configuration files for running and customizing experiments
├── data/               # Preprocessed partitioned data for FL clients
├── scripts/            # Data partitioning and simulation scripts
├── outputs/            # Timestamped outputs: logs, metrics, and best global model checkpoints per experiment
├── pyproject.toml      # Python project configuration and dependencies
└── README.md           # Project documentation and usage instructions
```

> **Note:** The `data` and `outputs` directories are created automatically upon executing the `partition_dataset` and `run_simulation` scripts, respectively.

## 🚀 Quick Start

### 方式 A：使用 Poetry（原生方式）
确保已安装 [Poetry](https://python-poetry.org/docs/) 且 Python 3.12+。

### 1. Install Dependencies
Navigate to the root of the repository and install dependencies using Poetry:

```sh
poetry install
```

### 2. Preprocess and Distribute Data
Once dependencies are installed, preprocess the dataset and distribute it to the appropriate clients using the following command:

```sh
poetry run partition-dataset [OPTIONS]
```

#### Available Arguments
- `dataset_name` (Required): Name of the dataset.
- `--num_clients` (Optional): Number of federated learning (FL) clients.
- `--type` (Optional): Partitioning type, either `homogeneous` or `heterogeneous`. Default is `homogeneous`.
- `--alpha` (Optional): Alpha parameter for the Dirichlet distribution.

> **Note 1:** To reproduce the data partitioning used in the paper for the CIFAR-10, MNIST, and Fashion-MNIST datasets, execute the following commands:
> ```sh 
> poetry run partition-dataset CIFAR10 --num_clients=10 --type=heterogeneous --alpha=0.1
> poetry run partition-dataset MNIST --num_clients=10 --type=heterogeneous --alpha=0.1
> poetry run partition-dataset FMNIST --num_clients=10 --type=heterogeneous --alpha=0.1
>```
> After, completing the steps for high skewed data distribution, repeat the same for mild skewed data distribution with `alpha=1.0`

> **Note 2:** At this stage, you may proceed with Steps 3 and 4 to configure your own simulation, or alternatively, execute the automated script used for the experiments presented in the paper by running
the following command: 
> ```sh 
> poetry run sh run_experiments.sh 
> ```
> The results of each experiment will be stored in timestamped directories within the `outputs` folder.


### 3. Set Configuration File
Set the configuration YAML file as an environment variable:

```sh
export config_file_name=config
```
The configs directory contains predefined YAML configuration files designed for simulating various attacks, such as `config_data_attack` for data specific attacks 
and `config_model_attack` for model specific attacks.
To apply a specific configuration, simply update the corresponding environment variable with the desired YAML file name.

### 4. Run the Simulation
Execute the simulation script using Poetry:

```sh
poetry run simulation
```

---

### 方式 B：不使用 Poetry（pip/conda）

#### 1) 使用 Conda（推荐，Windows 稳定）
```bash
# 在仓库根目录
conda env create -f environment.yml
conda activate fl_env
```

若 Conda 执行后仍缺少 PyTorch，可按 CPU 轮子补装：
```bash
python -m pip install --no-cache-dir torch==2.2.1 torchvision==0.17.1 -i https://download.pytorch.org/whl/cpu
```

#### 2) 仅使用 pip
```bash
python -m venv .venv
./.venv/Scripts/activate  # PowerShell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

#### 3) 划分数据（无需 Poetry）
```bash
# 通过模块运行（已在脚本内加入口守卫）
python -m scripts.partition_dataset CIFAR10 --num_clients=10 --type=heterogeneous --alpha=0.1
```

#### 4) 配置与运行模拟（无需 Poetry）
- 设置配置文件名（示例为无攻击配置）：
```bash
# PowerShell
$env:config_file_name='config_no_attack'
```

- 启动模拟：
```bash
python -c "from scripts.run_simulation import simulate; simulate()"
```

如需其它配置：`config_model_attack.yaml` 或 `config_data_attack.yaml`，将 `config_file_name` 改为对应前缀即可。

