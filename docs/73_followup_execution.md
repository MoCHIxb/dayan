# 云端优先、本地CPU收尾的补充实验安排

2026-12-01，所有者要求涉及Qwen3-8B/Mistral/Phi的工作优先在云端，其他工作本地处理。本轮先交付有限第一批，不自动把旧网格、全部历史重跑或大规模通用评价恢复为队列。

## 已完成证据

445次主体＋45次样本量新增，共490次唯一训练；原始云端CPU分析完成，本地复核下载的小包、490条128步/8dev曲线、517套混淆矩阵指标（含15复用）、18组描述性差值及2328个与补充包共有的哈希。私有报告在experiments/private_transfer/cloud_analysis_review_20261201/local_analysis.md。不将其称本地下载重审了全部主体原文件。

## 分工与顺序

|阶段|位置|内容|预算/状态|
|---|---|---|---|
|A|云端4090|三模型各两套新增few-shot、旧预测联合计数导出|6次完整400推理，零训练；本文件提供可运行入口|
|A收尾|本地CPU|24个预定比较的2000次分层配对测试bootstrap|等待A导出下载后执行；不改原LaMP统计|
|B|云端4090|Qwen/Mistral的LaMP500，BF16/NF4，三优化种子|拟12训练；独立新协议/长文本与全状态探针、私有数据同步尚待准备，不在A队列|
|C|云端4090|Qwen BF16的50/100条，三套新训练抽样、每套两优化种子|拟12训练；抽样来源/新协议及runner尚待准备，不在A队列|
|D|本地CPU|整合图表、质量/资源解释、更新结题报告|独立于云端模型运行，无需本地训练|

Phi保留分类跨基座对照，不擅自扩大此前提出的两基座LaMP预算。主观盲评/付费judge及大规模通用矩阵继续暂停。小规模通用指令检查先列为候选，尚未进入执行队列；不因此宣称无遗忘。

## A科学协议

仅从原500训练取两套各10条、每类一条的示例；顺序固定为原LABELS，排除历史最初10条并保证两套互不重复。Python Random选择种子20261201/20261202先固定，不按模型输出筛示例。任务说明、原始测试请求/标签、原生chat policy、BF16、greedy64、完整400和严格JSON评分保持原算法。没有新客户文本/答案合成，没有适配器训练，原few-shot和五种子微调预测全部复用。

新例子会改变prompt内容和长度，报告为示例集合变化，不把它视为单纯顺序消融。三套提示（历史一套＋新增两套）分别报告，不按测试分挑最佳，也不把三套示例随机性和五种子优化随机性混算。

A先要求此前all-scope云端CPU审计完成，并对其source_inventory的全部保留文件重新校验。prepare进行原始500/100/400哈希与示例选择、三个tokenizer的全部新prompt预算检查，不用GPU。绑定原输入、当前工具/协议、示例数据与已完成审计；run冻结状态只允许初次prepared或正常pause恢复。旧运行源码/20/24/65/66/69和原结果不修改。

六次生成单卡串行，每次完整400后独立评分并保存收据和哈希。共享旧pipeline锁和GPU guard；阶段日志、partial和失败保留，失败不自动重试。pause等当前400条完成后退出；不丢弃部分输出后自动重跑。

导出24个固定比较：每模型NF4减BF16、int8减BF16、BF16减原few-shot、n50/n100/n200减n500、BF16分别减两套新增few-shot，共8×3。差值均指五个固定优化种子的Macro-F1差均值。导出原标签/两系统五种子预测的联合模式计数，不含原文/测试ID；它仍属私有研究统计，不自动发布。

本地按真实类别分层，每类40条、有放回重采样2000次；每次五种子共同使用同一批测试样本，重新计算每个模型的Macro-F1再求差及种子均值。它是固定模型条件下的测试不确定性，优化种子差值SD另报；不重采样种子，不把5×400当独立样本。区间为未作多重比较校正的名义95%百分位区间，不能据此作全局显著、等效或确认性宣称。测试已被观察，明确探索性。与原LaMP语料级bootstrap是独立新分析，不替换原结果。

## 云端指令：第一批

确认旧任务已经完成、没有训练/分析进程后更新代码：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_research_followup.sh plan &&
bash scripts/cloud/run_research_followup.sh prepare
```

plan显示0训练、6生成、24比较。prepare必须显示followup_six_generations_prepared_not_started。它会核验旧原文件，读取数十GB权重做哈希是正常CPU/磁盘工作，并非加载GPU模型。

```bash
bash scripts/cloud/run_research_followup.sh run
```

在tmux等持久终端运行。不要重复启动；失败先保留日志交由诊断。

```bash
cat experiments/research_followup_v1/execution_state.json
nvidia-smi
# 若需暂停：
bash scripts/cloud/run_research_followup.sh pause
# 等paused_between_generations并核对进程退出后才可：
bash scripts/cloud/run_research_followup.sh run --resume
```

完成标记complete_six_fewshot_and_statistics_export_verified；下载：

- experiments/research_followup_v1/dayan-followup-statistics.tar.gz
- experiments/research_followup_v1/dayan-followup-statistics.tar.gz.sha256

小包只含计数/汇总/来源关联，不是原始预测备份。原云端轨迹、预测、数据、适配器不删除。

## 下载后本地CPU

将两文件放入D:\dayan\experiments\private_transfer，再运行（无需GPU，不安装新模型）：

```powershell
cd D:\dayan
$env:CUDA_VISIBLE_DEVICES=""
$env:OMP_NUM_THREADS="4"
$env:MKL_NUM_THREADS="4"
$env:OPENBLAS_NUM_THREADS="4"
& .venv/Scripts/python.exe scripts/analyze_followup_statistics.py --input experiments/private_transfer/dayan-followup-statistics.tar.gz --output experiments/private_transfer/followup_statistics_review_20261201
```

本地既有.venv已确认包含numpy，使用其Python执行CPU分析，不安装或更改训练依赖。输出目录必须全新；已有结果不覆盖。身份/来源/哈希/覆盖不符则停止，不把CPU计划/测试通过说成云端执行完成。
