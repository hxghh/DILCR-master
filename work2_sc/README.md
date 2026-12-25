# 第二个工作｜配对单细胞多组学聚类

本目录可整体复制到 Linux 服务器，不依赖第一个工作。只在服务器运行以下命令。PLAN.txt 是前期设计，实际文件名、数据类别数、运行参数和输出以本文及源码为准。未进行本地训练或运行测试。

## 1. 环境与运行

建议 Python 3.11。进入解压后的 work2_sc。若实验室已有兼容 PyTorch 环境，可省略新建环境。需要 GPU 时先按服务器驱动环境安装匹配的 PyTorch，再安装其余依赖。脚本默认检测 CUDA，未找到时使用 CPU。

    cd work2_sc
    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -c "import torch; print(torch.__version__,torch.cuda.is_available())"
    python -m unittest test_model
    bash run.sh smoke
    bash run.sh pilot
    bash run.sh main

smoke 仅在 InHouse 上跑四组，每组预训练 2 轮、联合 3 轮，验证流程。pilot 在 InHouse 上跑一个种子四组完整训练。main 在两套数据上分别跑四组、五个种子，共 40 次独立训练，每次预训练 50 轮、联合 100 轮。各模式输出分开。检查 smoke 的 loss.csv、qc.json 和 metrics.csv 后再决定是否启动正式实验。指定某块卡可用 CUDA_VISIBLE_DEVICES=0 bash run.sh main。脚本不向外上传数据。

包内含全部输入。download.py 对照 data/sources.json 做 SHA256 验证，文件齐全时不联网。缺失时从 GEO 或 GitHub 尝试补下。数据下载不需要 R。依赖安装仍需服务器已有环境、包源或离线安装包。prepare.py 从原始文件生成 data/processed/<数据集>/features.npz、labels.csv、qc.json。请勿在多个作业中同时重新预处理。

## 2. 数据及口径

- InHouse 使用 https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE148665 的 GSE148665_RAW.tar，RNA 33538 行、ADT 10 行，共 1372 个条码。用 BREMSC 的 truth_InHouse.csv 按条码配对。剔除 190 个 unknown 后，质控前 1182 个有注释细胞，6 类。
- 10X10k 使用 https://github.com/tarot0410/BREMSC/tree/master/data/RealData/10X10k 的 RNA500.csv、Protein.csv 及 truth_10X10k.csv。RNA 已由作者筛选为 500 个基因，ADT 14 行。7865 个条码中排除 1204 个 unknown，质控前 6661 个有注释细胞，7 类。归一化仅基于所提供的基因子集，不能当成全转录组复现实验。
- 两份标签均来自 https://github.com/tarot0410/BREMSC/tree/master/data/RealData ，相关论文 https://pmc.ncbi.nlm.nih.gov/articles/PMC7293045/ 。data/raw/tree.json 记录来源文件版本。两个同名 RDS 文件均来自 InHouse，仅存档，不用于训练。下载的 GitHub 文件均已按其 Git blob 标识核验。
- 实际 K 按注释中去除 unknown 后的唯一类别设置，与参考论文表格不同。保留 CD16+ 等小类。若质控后 K 改变，脚本会报错，请核实 qc.json。注释用于固定评价队列、指定 K 和评价，训练脚本本身不读取标签文件。这是已知 K 的同队列聚类，不是留出测试集预测。引用时注明来源、标签筛选和质控后的真实规模。
- 两模态按 Barcode 配对，移除零总量细胞。RNA 做每万归一化、log1p，InHouse 取至少 3 个细胞表达且对数表达方差最高的至多 2000 个基因。ADT 做 log1p。各自去除常量列并按列最大值缩放。详见 prepare.py。

## 3. 模型和实验

model.py 实现独立双编码器、公共与特异表示、双向对比损失、按细胞内两种模态注意力融合、变分重构和 Student-t 聚类头。双组学基线修改了原三组学的负样本与融合方式。train.py 先预训练，再用 KMeans 初始化中心。联合训练每 5 轮在未遮蔽的全量输入上刷新 P 及权重，使用固定末轮评价。置信度为 max(Q)，权重为 floor+(1-floor)×置信度，默认 floor=0.1。

- B0 双组学适配基线
- B1 固定概率随机掩码，默认独立遮蔽 20% 的非零项，每行至少保留一个信号，重构干净输入
- B2 仅置信度加权聚类
- B3 同时启用两项改进

单独跑一组的例子如下。tag 必须使用全新目录名，或在同一实验内按不同组别与种子追加。改变超参数必须更换 tag。

    python download.py
    python prepare.py
    python train.py --dataset InHouse --k 6 --group B3 --seed 0 --tag custom --rate 0.2 --floor 0.1
    python evaluate.py --tag custom --robust

## 4. 结果和恢复

results/<tag>/<数据集>/<组别>/seed_<种子>/ 包含配置、损失、pre.pt、joint.pt、prediction.npz（条码、嵌入、Q 和预测）、cells.csv。run.sh 自动跳过已产生 prediction.npz 的运行。中途中断请先移走不完整的 seed 目录再重跑，或用 bash run.sh main main_v2 写入新目录。训练不从半程检查点恢复。

评价结果在 results/<tag>/ 下。metrics.csv 含各次 ARI、NMI、AMI、匈牙利匹配 ACC、宏平均和各类召回率、实际簇数。summary.csv 含均值、标准差、次数。单种子标准差空白属正常。paired_deltas.csv 为可配对组的干净条件差值。RNA_PCA 和 Joint_PCA 是两项 KMeans 基线。--robust 在同一批细胞上额外遮蔽 10% 到 40% 非零项，固定已训练中心，输出各数据集的鲁棒性 PDF。检查稀有类召回率与塌缩情况，不按标签筛选最佳轮次。当前包不含 Seurat WNN、UMAP 或外部方法复现。
