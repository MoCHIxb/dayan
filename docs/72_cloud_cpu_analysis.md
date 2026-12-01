# 云端只读CPU证据核验与小包分析

2026-12-01。主体完整轨迹不便下载，改为在所有者云端读取原件、核对并分析，只下载体积较小的结果包。入口 `scripts/cloud/analyze_evidence_cpu.sh`，默认scope=all（主体445＋新增45，规模曲线含15组主体复用）。scope=main只分析主体。新增脚本与说明不在旧训练输入的固定文件列表中，不修改任何旧科学源码、协议或实验文件。

## 执行与输出

确认两轮任务已经完成且调度器退出后，更新代码：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/analyze_evidence_cpu.sh plan
```

正式分析（CPU与磁盘读取，无模型加载、GPU训练、生成、付费API或新bootstrap）：

```bash
bash scripts/cloud/analyze_evidence_cpu.sh run --scope all
```

独立输出到 `experiments/cloud_analysis_v1/analysis_年月日_时分秒/`，不覆盖已有目录。和实验调度共享互斥锁，失败保存failure.json，不自动重试；不会调用旧report函数改写原汇总或完成状态。权重作为输入文件流式计算哈希，每个路径只读一次并缓存签名，避免490次重复读取同一模型。耗时取决于磁盘和留存文件数量；虽会读取权重字节，但不将其加载为张量或占用GPU。

成功后控制台给出 `dayan-cloud-analysis.tar.gz` 及SHA256，下载该包和同名 `.sha256` 到本地 `D:\dayan\experiments\private_transfer` 即可。常见为数MB级，具体以实际输出为准。GitHub连接失败时可用提供的离线Git bundle先更新；不重新下载模型或重跑实验。

## 核验范围

- 原445操作范围、原始全局manifest和输入哈希，与实际代码、环境版本、数据和模型资产一致。
- 445个主run、45个新增run的保留清单、删除账本、128步loss轨迹、8次完整dev、最佳/最终检查点元数据、adapter哈希、会话资源与阶段收据。
- 每组完整400预测的ID、原始参考、严格原分类评分、各类混淆/召回、无效输出，并要求重算值与旧审计、最终汇总一致。
- 12套LLM基线的原400预测重评分；补充500条对应主体15组复用，最终60组与12个五种子单元一致。
- 既存500条字符TF-IDF质心结果重算并核对；50/100/200复用同一个冻结train-only算法新增CPU描述性参照，不伪称它们是先前主协议冻结结果。
- 保留的二进制逐文件校验；被精简的二进制只按原删除前哈希与账本核对，不能重新重放。未选680条件及额外8组旧结果不混入主体，未盘点所有诊断目录或云盘其他文件。

## 下载小包内容

- `report.md`：共同配方质量/资源、规模曲线数表、基线、异常及解释边界。
- `main_cells.csv`：89个五种子单元；`sample_size_cells.csv`：12个规模单元。
- `training_curves.csv.gz`：490个唯一训练run的数值loss/dev loss/梯度范数/学习率/epoch，不含客户文本或测试ID。
- `paired_seed_differences.csv`：固定共同配方的6组量化对照、3组few-shot对照和9组样本量对照，只报告五优化种子描述性差值/SD，不是显著性或测试重采样区间。
- `diagnostics.json`：原严格判分下的无效输出原因计数及目录标签子串计数，不导出原文，也不以子串命中推断语义正确或量化异常根因。
- `centroid_baselines.json`、两轮`*_results_verified.json`、`source_inventory.json`、`audit.json`与分析状态。

检修恢复条件的完整时间/峰值不完整，成本均值排除该条件并报告有效种子数，质量记录仍保留。原LaMP统计不运行或改变，不自动按最高test分推荐最优参数。不含模型权重、优化器、客户消息、逐条预测或逐条数据ID。

小包用于结果核验、绘图与报告撰写，不替代原件异地备份；原始证据继续保留在持久云盘，不能因为小包下载完成而删除原实验目录。当前只有本地CPU隔离回归，云端实际分析成功须看原运行输出和audit.json，而非宣称已完成。
