<div align="right">
  <a href="README.md">English</a> · <b>简体中文</b>
</div>

<div align="center">
<h1><img width="30" src="https://madewithml.com/static/images/rounded_logo.png">&nbsp;<a href="https://madewithml.com/">Made With ML</a></h1>
设计（Design）· 开发（Develop）· 部署（Deploy）· 迭代（Iterate）
<br>
加入 40,000+ 开发者的行列，一起学习如何负责任地用机器学习创造真实商业价值。
    <br>
</div>

<br>

<div align="center">
    <a target="_blank" href="https://madewithml.com/"><img src="https://img.shields.io/badge/Subscribe-40K-brightgreen"></a>&nbsp;
    <a target="_blank" href="https://github.com/GokuMohandas/Made-With-ML"><img src="https://img.shields.io/github/stars/GokuMohandas/Made-With-ML.svg?style=social&label=Star"></a>&nbsp;
    <a target="_blank" href="https://www.linkedin.com/in/goku"><img src="https://img.shields.io/badge/style--5eba00.svg?label=LinkedIn&logo=linkedin&style=social"></a>&nbsp;
    <a target="_blank" href="https://twitter.com/GokuMohandas"><img src="https://img.shields.io/twitter/follow/GokuMohandas.svg?label=Follow&style=social"></a>
    <br>
    🔥&nbsp; 位列 GitHub 最受欢迎的<a href="https://github.com/GokuMohandas/Made-With-ML" target="_blank">顶级机器学习仓库</a>之列
</div>

<br>
<hr>

## 课程内容

学习如何将机器学习（ML）与软件工程实践相结合，完成生产级机器学习应用的设计、开发、部署与持续迭代。

- 课程主页：https://madewithml.com/
- 配套代码：[GokuMohandas/Made-With-ML](https://github.com/GokuMohandas/Made-With-ML)

<a href="https://madewithml.com/#course">
  <img src="https://madewithml.com/static/images/lessons.png" alt="lessons">
</a>

## 课程概览

在本课程中，我们将带您走完从实验阶段（设计与开发）到生产上线（部署与迭代）的完整旅程。通过工程演进的视角，逐一剖析并构建出一个*可靠*的生产级系统所需的各个核心组件。

<blockquote>
  <img width=20 src="https://upload.wikimedia.org/wikipedia/commons/thumb/0/09/YouTube_full-color_icon_%282017%29.svg/640px-YouTube_full-color_icon_%282017%29.svg.png">&nbsp; 请务必观看下方视频，快速了解我们将要亲手构建的完整系统。
</blockquote>

<div align="center">
  <a href="https://youtu.be/AWgkt8H8yVo"><img src="https://img.youtube.com/vi/AWgkt8H8yVo/0.jpg" alt="Course overview video"></a>
</div>

<br>

- **💡 第一性原理（First principles）**：在一头扎进代码之前，先从第一性原理出发透彻理解每一个机器学习核心概念。
- **💻 工程最佳实践（Best practices）**：在机器学习模型开发与部署全流程中全面落地软件工程最佳实践。
- **📈 弹性扩展（Scale）**：全程使用 Python 轻松扩展机器学习工作负载（数据处理、训练、超参调优、在线服务），无需再学习全新的编程语言。
- **⚙️ MLOps 全链路（MLOps）**：在构建端到端机器学习系统的过程中，有机串联实验追踪、自动化测试、模型服务、任务编排等 MLOps 核心组件。
- **🚀 从开发到生产（Dev to Prod）**：掌握如何快速、可靠地将应用从开发环境平滑迁移到生产环境，无需改动业务代码或重写基础设施管理逻辑。
- **🐙 持续集成与部署（CI/CD）**：学习如何搭建成熟的 CI/CD 工作流，以模块化且可对接任意技术栈的方式持续训练并上线更优质的模型。

## 适用人群

机器学习并非一个孤立封闭的行业，而是一种适用于任何角色的数据思维范式：

- **👩‍💻 各类开发工程师**：无论您是软件工程师、基础设施工程师还是数据科学家，机器学习正日益成为您所开发产品中的关键组成部分。
- **👩‍🎓 在校生与应届毕业生**：掌握工业界真正所需的实战工程技能，弥合高校课程与企业一线实践之间的鸿沟。
- **👩‍💼 产品与技术管理团队**：希望建立扎实的技术认知基础，从而打造由机器学习驱动的卓越、可靠产品。

## 环境搭建

建议结合[官方课程页面](https://madewithml/#course)学习，以获取本仓库内容更为详尽的分步讲解。下面各节同时提供了**本地笔记本电脑**与 **Anyscale 云集群**两套操作指引，请根据您实际使用的环境展开对应 `►` 折叠面板（默认展开 Anyscale 指引）。如果您希望直接借助 Anyscale 来运行本课程——在那里我们已为您准备好**结构化流程**、**GPU 算力**和**学习社区**，助您一天之内掌握全部内容——欢迎加入我们的下一期直播训练营 → [点击此处报名](https://4190urw86oh.typeform.com/madewithml)！

### 计算集群配置

首先，我们需要配置运行环境与计算集群资源。

<details>
  <summary>本地环境（Local）</summary><br>
  您的个人笔记本电脑（单机）将直接作为集群运行：其中一个 CPU 核心担任头节点（head node），其余部分 CPU 核心担任工作节点（worker nodes）。本课程的所有代码均可直接在任意个人电脑上运行，只是执行耗时相对于大型集群会稍长一些。
</details>

<details open>
  <summary>Anyscale 云环境</summary><br>

  我们可以通过 [Anyscale 网页控制台 UI](https://console.anyscale.com/o/madewithml/workspaces/add/blank) 创建一个 [Anyscale Workspace](https://docs.anyscale.com/develop/workspaces/get-started)：

  ```md
  - Workspace name: `madewithml`
  - Project: `madewithml`
  - Cluster environment name: `madewithml-cluster-env`
  # 勾选 `Select from saved configurations`
  - Compute config: `madewithml-cluster-compute-g5.4xlarge`
  ```

  > 或者，您也可以通过 [Anyscale CLI](https://docs.anyscale.com/reference/anyscale-cli) 执行 `anyscale workspace create ...` 命令来创建工作区。

</details>

<details>
  <summary>其他平台（云厂商、Kubernetes、本地私有集群）</summary><br>

  如果您不希望使用个人电脑或 Anyscale 完成本课程，还可以选择以下部署方式：

  - 部署在 [AWS 与 GCP](https://docs.ray.io/en/latest/cluster/vms/index.html#cloud-vm-index) 上（社区同时维护了 Azure 与阿里云集成方案）。
  - 通过官方支持的 KubeRay 项目部署在 [Kubernetes](https://docs.ray.io/en/latest/cluster/kubernetes/index.html#kuberay-index) 上。
  - 手动将 Ray 部署至[本地私有化集群（on-prem）](https://docs.ray.io/en/latest/cluster/vms/user-guides/launching-clusters/on-premises.html#on-prem)或[未在此列出的其他平台](https://docs.ray.io/en/latest/cluster/vms/user-guides/community/index.html#ref-cluster-setup)。

</details>

### Git 仓库配置

按以下步骤创建您自己的 GitHub 仓库：[创建新仓库](https://github.com/new) → 命名为 `Made-With-ML` → 勾选 `Add a README file`（**非常关键**，此步骤会初始化创建 `main` 分支）→ 向下滚动并点击 `Create repository`。

现在可以将包含全部课程代码的仓库克隆至当前目录：

```bash
git clone https://github.com/GokuMohandas/Made-With-ML.git .
```

### 环境变量与凭证

```bash
touch .env
```
```bash
# Inside .env
GITHUB_USERNAME="CHANGE_THIS_TO_YOUR_USERNAME"  # ← CHANGE THIS
```
```bash
source .env
```

### 虚拟环境配置

<details>
  <summary>本地环境（Local）</summary><br>

  ```bash
  export PYTHONPATH=$PYTHONPATH:$PWD
  python3 -m venv venv  # recommend using Python 3.10
  source venv/bin/activate  # on Windows: venv\Scripts\activate
  python3 -m pip install --upgrade pip setuptools wheel
  python3 -m pip install -r requirements.txt
  pre-commit install
  pre-commit autoupdate
  ```

  > 强烈推荐使用 Python `3.10` 版本，并借助 [pyenv](https://github.com/pyenv/pyenv)（macOS）或 [pyenv-win](https://github.com/pyenv-win/pyenv-win)（Windows）进行版本管理。

</details>

<details open>
  <summary>Anyscale 云环境</summary><br>

  我们在创建 Anyscale Workspace 时指定的集群镜像已经预配置好所需的 Python 版本与依赖库，因此只需运行以下命令即可：
  ```bash
  export PYTHONPATH=$PYTHONPATH:$PWD
  pre-commit install
  pre-commit autoupdate
  ```

</details>

## 交互式 Notebook

请先打开 [Jupyter Notebook](notebooks/madewithml.ipynb)，通过交互方式逐步体验核心机器学习工作负载。

<div align="center">
  <img src="https://madewithml.com/static/images/mlops/systems-design/workloads.png">
</div>

<details>
  <summary>本地环境（Local）</summary><br>

  ```bash
  # Start notebook
  jupyter lab notebooks/madewithml.ipynb
```

</details>

<details open>
  <summary>Anyscale 云环境</summary><br>

  点击 Anyscale Workspace 页面右上角的 Jupyter 图标 &nbsp;<img width=15 src="https://upload.wikimedia.org/wikipedia/commons/thumb/3/38/Jupyter_logo.svg/1200px-Jupyter_logo.svg.png">&nbsp;，即可在新标签页打开 JupyterLab 实例；随后进入 `notebooks` 目录并打开 `madewithml.ipynb` 文件即可开始。

</details>


## 工程化脚本（Scripts）

接下来我们将遵循软件工程最佳实践（单元测试、文档、日志记录、模型服务、版本控制等），使用模块化 Python 脚本来执行同样的机器学习工作负载。此前在 Notebook 中实现的核心代码已被重构拆分为以下脚本模块：

```bash
madewithml
├── config.py
├── data.py
├── evaluate.py
├── models.py
├── predict.py
├── serve.py
├── train.py
├── tune.py
└── utils.py
```

**注意**：请根据您当前设备的计算资源修改下方命令中的 `--num-workers`、`--cpu-per-worker` 与 `--gpu-per-worker` 参数值。例如，如果您使用的是本地个人笔记本电脑，一组合理的参数配置为 `--num-workers 6 --cpu-per-worker 1 --gpu-per-worker 0`。

### 模型训练（Training）
```bash
export EXPERIMENT_NAME="llm"
export DATASET_LOC="https://raw.githubusercontent.com/GokuMohandas/Made-With-ML/main/datasets/dataset.csv"
export TRAIN_LOOP_CONFIG='{"dropout_p": 0.5, "lr": 1e-4, "lr_factor": 0.8, "lr_patience": 3}'
python madewithml/train.py \
    --experiment-name "$EXPERIMENT_NAME" \
    --dataset-loc "$DATASET_LOC" \
    --train-loop-config "$TRAIN_LOOP_CONFIG" \
    --num-workers 1 \
    --cpu-per-worker 3 \
    --gpu-per-worker 1 \
    --num-epochs 10 \
    --batch-size 256 \
    --results-fp results/training_results.json
```

### 超参数调优（Tuning）
```bash
export EXPERIMENT_NAME="llm"
export DATASET_LOC="https://raw.githubusercontent.com/GokuMohandas/Made-With-ML/main/datasets/dataset.csv"
export TRAIN_LOOP_CONFIG='{"dropout_p": 0.5, "lr": 1e-4, "lr_factor": 0.8, "lr_patience": 3}'
export INITIAL_PARAMS="[{\"train_loop_config\": $TRAIN_LOOP_CONFIG}]"
python madewithml/tune.py \
    --experiment-name "$EXPERIMENT_NAME" \
    --dataset-loc "$DATASET_LOC" \
    --initial-params "$INITIAL_PARAMS" \
    --num-runs 2 \
    --num-workers 1 \
    --cpu-per-worker 3 \
    --gpu-per-worker 1 \
    --num-epochs 10 \
    --batch-size 256 \
    --results-fp results/tuning_results.json
```

### 实验追踪（Experiment tracking）

我们使用 [MLflow](https://mlflow.org/) 来记录训练实验指标并管理模型仓库，并通过 [MLflow Tracking UI](https://www.mlflow.org/docs/latest/tracking.html#tracking-ui) 可视化查看实验结果。教程中暂时将实验结果保存在本地目录，但请注意在真实生产环境中应配置统一的中心化存储位置，方便整个团队共享追踪所有成员的实验记录——您可以低成本快速自建 MLflow 服务器，或选用 [Weights & Biases](https://wandb.ai/site)、[Comet](https://www.comet.ml/) 等托管平台。

```bash
export MODEL_REGISTRY=$(python -c "from madewithml import config; print(config.MODEL_REGISTRY)")
mlflow server -h 0.0.0.0 -p 8080 --backend-store-uri $MODEL_REGISTRY
```

<details>
  <summary>本地环境（Local）</summary><br>

  如果您在本地笔记本电脑上运行，只需在浏览器访问 <a href="http://localhost:8080/" target="_blank">http://localhost:8080/</a> 即可查看 MLflow 仪表盘。

</details>

<details open>
  <summary>Anyscale 云环境</summary><br>

  如果您使用的是 <a href="https://docs.anyscale.com/develop/workspaces/get-started" target="_blank">Anyscale Workspaces</a>，需要先将 MLflow 服务的端口暴露出来。请在 Anyscale Workspace 终端中运行以下命令以生成 MLflow 服务的公网访问地址：

  ```bash
  APP_PORT=8080
  echo https://$APP_PORT-port-$ANYSCALE_SESSION_DOMAIN
  ```

</details>

### 模型评估（Evaluation）
```bash
export EXPERIMENT_NAME="llm"
export RUN_ID=$(python madewithml/predict.py get-best-run-id --experiment-name $EXPERIMENT_NAME --metric val_loss --mode ASC)
export HOLDOUT_LOC="https://raw.githubusercontent.com/GokuMohandas/Made-With-ML/main/datasets/holdout.csv"
python madewithml/evaluate.py \
    --run-id $RUN_ID \
    --dataset-loc $HOLDOUT_LOC \
    --results-fp results/evaluation_results.json
```
```json
{
  "timestamp": "June 09, 2023 09:26:18 AM",
  "run_id": "6149e3fec8d24f1492d4a4cabd5c06f6",
  "overall": {
    "precision": 0.9076136428670714,
    "recall": 0.9057591623036649,
    "f1": 0.9046792827719773,
    "num_samples": 191.0
  },
...
```

### 模型推理（Inference）
```bash
export EXPERIMENT_NAME="llm"
export RUN_ID=$(python madewithml/predict.py get-best-run-id --experiment-name $EXPERIMENT_NAME --metric val_loss --mode ASC)
python madewithml/predict.py predict \
    --run-id $RUN_ID \
    --title "Transfer learning with transformers" \
    --description "Using transformers for transfer learning on text classification tasks."
```
```json
[{
  "prediction": [
    "natural-language-processing"
  ],
  "probabilities": {
    "computer-vision": 0.0009767753,
    "mlops": 0.0008223939,
    "natural-language-processing": 0.99762577,
    "other": 0.000575123
  }
}]
```

### 模型在线服务（Serving）

<details>
  <summary>本地环境（Local）</summary><br>

  ```bash
  # Start
  ray start --head
  ```

  ```bash
  # Set up
  export EXPERIMENT_NAME="llm"
  export RUN_ID=$(python madewithml/predict.py get-best-run-id --experiment-name $EXPERIMENT_NAME --metric val_loss --mode ASC)
  python madewithml/serve.py --run_id $RUN_ID
  ```

  服务启动后，即可通过 cURL、Python 等客户端调用预测接口：

  ```python
  # via Python
  import json
  import requests
  title = "Transfer learning with transformers"
  description = "Using transformers for transfer learning on text classification tasks."
  json_data = json.dumps({"title": title, "description": description})
  requests.post("http://127.0.0.1:8000/predict", data=json_data).json()
  ```

  ```bash
  ray stop  # shutdown
  ```

</details>

<details open>
  <summary>Anyscale 云环境</summary><br>

  在 Anyscale Workspaces 中，Ray 集群已在后台自动运行，因此无需像本地环境那样手动执行启动/停止命令。

  ```bash
  # Set up
  export EXPERIMENT_NAME="llm"
  export RUN_ID=$(python madewithml/predict.py get-best-run-id --experiment-name $EXPERIMENT_NAME --metric val_loss --mode ASC)
  python madewithml/serve.py --run_id $RUN_ID
  ```

  服务启动后，即可通过 cURL、Python 等客户端调用预测接口：

  ```python
  # via Python
  import json
  import requests
  title = "Transfer learning with transformers"
  description = "Using transformers for transfer learning on text classification tasks."
  json_data = json.dumps({"title": title, "description": description})
  requests.post("http://127.0.0.1:8000/predict", data=json_data).json()
  ```

</details>

### 自动化测试（Testing）
```bash
# Code
python3 -m pytest tests/code --verbose --disable-warnings

# Data
export DATASET_LOC="https://raw.githubusercontent.com/GokuMohandas/Made-With-ML/main/datasets/dataset.csv"
pytest --dataset-loc=$DATASET_LOC tests/data --verbose --disable-warnings

# Model
export EXPERIMENT_NAME="llm"
export RUN_ID=$(python madewithml/predict.py get-best-run-id --experiment-name $EXPERIMENT_NAME --metric val_loss --mode ASC)
pytest --run-id=$RUN_ID tests/model --verbose --disable-warnings

# Coverage
python3 -m pytest tests/code --cov madewithml --cov-report html --disable-warnings  # html report
python3 -m pytest tests/code --cov madewithml --cov-report term --disable-warnings  # terminal report
```

## 生产级部署（Production）

从这一步开始，为了将我们的应用正式部署至生产环境，您需要使用 Anyscale，或在您自行运维的[云虚拟机（cloud VM）](https://docs.ray.io/en/latest/cluster/vms/index.html#cloud-vm-index) / [私有集群（on-prem）](https://docs.ray.io/en/latest/cluster/vms/user-guides/launching-clusters/on-premises.html#on-prem)上运行（搭配 Ray）。若未使用 Anyscale，具体执行命令会[略有差异](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/index.html)，但底层架构理念完全一致。

> 如果您不想亲自从头搭建全套基础设施，强烈推荐加入我们的[下一期直播训练营](https://4190urw86oh.typeform.com/madewithml){:target="_blank"}——我们将为您预先配齐全部生产环境设施，让您得以全心专注于机器学习本身。

<div align="center">
  <img src="https://madewithml.com/static/images/mlops/jobs_and_services/manual.png">
</div>

### 身份认证（Authentication）

如果您使用 Anyscale Workspaces，下方凭证环境变量已由平台**自动配置**完毕，无需手动设置；但如果您在本地或 Anyscale Jobs/Services 托管集群之外运行部署命令，则需要显式设置这些凭证：

``` bash
export ANYSCALE_HOST=https://console.anyscale.com
export ANYSCALE_CLI_TOKEN=$YOUR_CLI_TOKEN  # retrieved from Anyscale credentials page
```

### 集群运行环境（Cluster environment）

集群运行环境决定了工作负载**在何处以及基于何种系统/依赖运行**。我们已在项目中为您备好这份[集群环境配置](./deploy/cluster_env.yaml)，但您也可以按如下命令自行构建或更新环境：

```bash
export CLUSTER_ENV_NAME="madewithml-cluster-env"
anyscale cluster-env build deploy/cluster_env.yaml --name $CLUSTER_ENV_NAME
```

### 计算资源配置（Compute configuration）

计算资源配置决定了工作负载将**使用何种规格的计算硬件**。我们已预先为您提供了[计算配置](./deploy/cluster_compute.yaml)，您也可以按如下命令自行创建：

```bash
export CLUSTER_COMPUTE_NAME="madewithml-cluster-compute-g5.4xlarge"
anyscale cluster-compute create deploy/cluster_compute.yaml --name $CLUSTER_COMPUTE_NAME
```

### Anyscale Jobs 批处理任务

现在我们已准备好运行端到端机器学习任务了。为了演示方便，我们将全部任务整合进了同一个[作业配置](./deploy/jobs/workloads.yaml)，您当然也可以为每个环节（训练、评估等）拆分为独立作业。请先修改 [`workloads.yaml`](./deploy/jobs/workloads.yaml) 中的 `$GITHUB_USERNAME` 占位符：
```yaml
runtime_env:
  working_dir: .
  upload_path: s3://madewithml/$GITHUB_USERNAME/jobs  # <--- CHANGE USERNAME (case-sensitive)
  env_vars:
    GITHUB_USERNAME: $GITHUB_USERNAME  # <--- CHANGE USERNAME (case-sensitive)
```

这里的 `runtime_env` 指定将当前 `working_dir` 上传至 S3 存储桶，以便执行 Anyscale Job 的所有工作节点都能读取最新代码；随后环境变量 `GITHUB_USERNAME` 将用于把作业产出（供后续在线服务加载使用）归档到 S3 指定路径。

现在即可提交作业，运行全流程机器学习任务：
```bash
anyscale job submit deploy/jobs/workloads.yaml
```

### Anyscale Services 在线模型服务

在模型训练与评估任务完成之后，即可正式上线模型推理服务。与 Anyscale Jobs 配置类似，请务必先替换 [`serve_model.yaml`](./deploy/services/serve_model.yaml) 中的 `$GITHUB_USERNAME`：

```yaml
ray_serve_config:
  import_path: deploy.services.serve_model:entrypoint
  runtime_env:
    working_dir: .
    upload_path: s3://madewithml/$GITHUB_USERNAME/services  # <--- CHANGE USERNAME (case-sensitive)
    env_vars:
      GITHUB_USERNAME: $GITHUB_USERNAME  # <--- CHANGE USERNAME (case-sensitive)
```

接着执行以下命令即可发布、调用、回滚或下线服务：
```bash
# Rollout service
anyscale service rollout -f deploy/services/serve_model.yaml

# Query
curl -X POST -H "Content-Type: application/json" -H "Authorization: Bearer $SECRET_TOKEN" -d '{
  "title": "Transfer learning with transformers",
  "description": "Using transformers for transfer learning on text classification tasks."
}' $SERVICE_ENDPOINT/predict/

# Rollback (to previous version of the Service)
anyscale service rollback -f $SERVICE_CONFIG --name $SERVICE_NAME

# Terminate
anyscale service terminate --name $SERVICE_NAME
```

### 持续集成与持续部署（CI/CD）

每次修改代码都手动重跑部署流程并不现实——借助 GitHub Actions，我们可以将这一整套流程完全自动化！

<div align="center">
  <img src="https://madewithml.com/static/images/mlops/cicd/cicd.png">
</div>

1. 创建一个新 Git 分支以保存更改并触发 CI/CD 工作流：
```bash
git remote set-url origin https://github.com/$GITHUB_USERNAME/Made-With-ML.git  # <-- CHANGE THIS to your username
git checkout -b dev
```

2. 前往您个人 GitHub 仓库的 [`/settings/secrets/actions`](https://github.com/GokuMohandas/Made-With-ML/settings/secrets/actions) 页面配置必要的认证密钥：

``` bash
export ANYSCALE_HOST=https://console.anyscale.com
export ANYSCALE_CLI_TOKEN=$YOUR_CLI_TOKEN  # retrieved from https://console.anyscale.com/o/madewithml/credentials
```

3. 现在您可以在新分支（请勿直接在 `main` 分支修改）中开发提交代码并推送至 GitHub。首次向仓库推送代码前，请先完成 Git 身份与凭据配置：

```bash
git config --global user.name $GITHUB_USERNAME  # <-- CHANGE THIS to your username
git config --global user.email you@example.com  # <-- CHANGE THIS to your email
git add .
git commit -m ""  # <-- CHANGE THIS to your message
git push origin dev
```

随后系统会提示输入用户名与密码（即 Personal Access Token 个人访问令牌）。可按以下步骤生成令牌：[新建 GitHub 个人访问令牌](https://github.com/settings/tokens/new) → 填写名称 → 勾选 `repo` 与 `workflow` 权限 → 向下滚动点击 `Generate token` → 复制生成的令牌，并在终端要求输入密码时粘贴即可。

4. 接下来您可以基于该分支向 `main` 分支发起一个 Pull Request，这将自动触发 [workloads 工作流](/.github/workflows/workloads.yaml)。当该工作流（Anyscale Jobs）成功运行完成后，系统会自动把本次训练与评估结果直接以评论形式回写到 PR 页面中：

<div align="center">
  <img src="https://madewithml.com/static/images/mlops/cicd/comments.png">
</div>

5. 如果您对评测结果满意，只需将该 PR 合并进 `main` 分支，就会自动触发 [serve 工作流](/.github/workflows/serve.yaml)，将新版模型服务自动滚动发布到生产环境！

### 持续学习（Continual learning）

部署完 CI/CD 自动化发布链路后，我们便可以将精力聚焦于模型的持续优化。基于这一坚实架构，您可以非常轻松地接入定时调度任务（cron）、[数据流水线](https://madewithml.com/courses/mlops/data-engineering/)、基于[监控系统](https://madewithml.com/courses/mlops/monitoring/)的数据漂移告警以及[在线评估](https://madewithml.com/courses/mlops/evaluation/#online-evaluation)等高级能力，甚至可以在 PR 评论中直接附加当前实验版本与现网生产模型效果的自动对比报告。

<div align="center">
  <img src="https://madewithml.com/static/images/mlops/cicd/continual.png">
</div>

## 常见问题（FAQ）

### Jupyter Notebook 内核配置

在使用 Jupyter 打开 Notebook 时遇到环境或内核问题？默认情况下，Jupyter 会自动识别并使用当前虚拟环境中的内核，但您也可以通过以下命令手动将其注册到 Jupyter 中：
```bash
python3 -m ipykernel install --user --name=venv
```
完成后重新打开任意 Notebook → 点击顶部菜单栏 `Kernel` → `Change Kernel` → 选择 `venv` 即可。如需查看或卸载该内核，可运行：
```bash
jupyter kernelspec list
jupyter kernelspec uninstall venv
```

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月24日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
