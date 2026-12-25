# B4 增量实验包

在实验室服务器的 work2_sc 目录解压，新增 b4/。沿用原 DILCR 环境和已处理数据。请保留 results/main 下的旧模型。所有新增输出均在 b4/results 内。原 run.sh、模型、数据及四组结果不需要改动。停用时移走整个 b4 即可，先备份需要的结果。

## 运行

    bash b4/run_b4.sh pilot
    nohup bash b4/run_b4.sh main > b4/main.log 2>&1 &
    tail -f b4/main.log

pilot 是 InHouse seed 0 的完整训练及七组比较。确认流程成功后再启动 main。两者共享默认标签 main，已完成且参数相同的 B4 自动跳过，合计 10 次新增训练。勿同时启动两个训练脚本。仅重新评价用 bash b4/run_b4.sh report。若中断，先把未完成的 seed 目录移到别处，或换新标签，例如 bash b4/run_b4.sh main retry1。对同一标签重做报告将更新该标签下的新报表。

## 实验设计

沿用此前 CPU 运行方式、2 个数据集、5 个种子、固定 20% 随机掩码、50 轮预训练和 100 轮联合训练。为保持 B1 随机序列，完整重做预训练，避免只加载 pre.pt 而缺少训练后随机发生器状态。在相同运行环境下可对照 B1、B4 的预训练日志。原对照组只读，无需重新训练。

B4 是 B1 加 0.05 × KL(stopgrad(Q_clean) || Q_masked)，按细胞取平均，仅用于联合阶段，不使用置信度加权。每批干净输入走 eval + no_grad 路径，不抽样、不反传，随后恢复训练模式。原聚类项仍每 5 轮由全量干净输入生成锐化目标 P。新增损失使用逐批更新的未锐化分布 Q。此前 B1 已有跨扰动约束，需通过 B4 与 B1 的配对差异判断额外贡献。该方案是在查看前一轮结果后设计的探索性分析。

## 检查

启动器在服务器运行 test_b4.py，检查 KL 方向、干净分支停止梯度、训练模式恢复及随机数状态。需要原 data/processed 和 results/main 下所有涉及的 config.json、prediction.npz、joint.pt。比较脚本验证条码和干净预测。若 CPU 重算不一致会停止，先核实原运行设备、PyTorch 版本和数据，避免混用不同实验。

默认结果位于 b4/results/main/。训练文件在 <数据集>/B4/seed_<编号>/ 中，consistency 列为乘系数前的 KL。单种子报告在 pilot_report/，正式报告在 report/。
- metrics.csv 记录每次扰动结果、实际遮蔽率、变更预测的细胞数 changed、嵌入平均位移 embedding_shift 和各类召回。位移只适合在同一模型内比较。
- seed_means.csv 先对每个训练种子的 3 次独立遮蔽取平均。summary.csv 再按训练种子汇总均值、标准差与样本数。pilot 只有一个种子，标准差为空。
- paired_deltas.csv 为 B4 减 B1、B0、B3 或 Joint_PCA 的逐种子差值。主要看 B4-B1 的干净 ARI、40% 遮蔽 ARI、种子间波动和小类召回。保留所有种子，负结果同样报告。

每个训练种子及扰动级别对七种方法共享输入，非零项遮蔽率为 10%、20%、30%、40%，首轮使用原脚本的扰动种子。PCA、缩放系数及 KMeans 中心只用干净数据拟合一次。三次遮蔽的均值可能和旧版单次报表不同。报告限于同队列人工遮蔽。
