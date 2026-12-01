# Qwen真实训练数据重新抽样：12次独立云端实验

2026-12-01。所有者要求继续后续实验，模型相关工作云端优先。第一批三基座六次few-shot与本地24项统计已完成；本批回答固定小样本结果对训练记录选择的敏感性，不扩大Rank/Alpha矩阵。

## 科学设计

Qwen3-8B，BF16 LoRA，r16/Alpha32，原七投影、学习率1e-4、microbatch1/累积16、128更新步、每16步完整100条dev，共8次，最低dev loss选checkpoint；完整400官方test及严格JSON评分不变。500候选池来自原banking77_8b_v1/n500，保持真实原文/标签，排除重叠的原构建规则不变。

三套数据选择种子20261203/20261207/20261211。每套先按类别及ID排序，独立Python Random打乱每类原50条，然后按原类别顺序交错取样。50条是同套100条的逐字节前缀，每类5/10条。三套之间允许正常抽样重叠，不人为挑选难例/好例；只改变训练条目及顺序，dev/test保持原字节。

每套两优化种子20261113/20261117，因此3数据抽样×2样本量×2优化种子=12新训练/48阶段。数据选择种子与优化种子分别记录，不以6次运行的单一SD假装区分两种变异。先报告各数据集两优化种子的均值/SD，再报告三套数据集均值的描述性变动。不能外推为从全部BANKING77总体抽样，仍只取自固定500候选池；测试已观察，为探索性补充。

旧500/100/400数据、445主体、45规模补充及原20/24/65/66/69协议/科学代码均不改。新增train/evaluate/audit/compact_research_resampling独立版本，以原sample-size科学体为基底，仅改独立协议/配置、路径、数据选择元信息和输入指纹；保留Trainer、mask、生成、严格评分、全状态恢复及审计算法。新数据在data/processed/research_data_resampling_v1，新运行experiments/research_data_resampling_v1，绝不接管旧目录。

## 证据与保护

prepare只做CPU数据构建、原all-scope分析inventory重哈希、第一批完成/导出核验、原500条所有1000记录原生token预算与模型头检查，不启动训练。复用原Qwen BF16最大Rank恢复探针，只因本批仍是相同架构/配置/token上界且训练样本来自已经全部核验过的500；不把它视为LaMP长文本探针。

run显式单卡串行，同旧pipeline/GPU锁；训练每16步保存完整状态和暂停边界。任何失败保留，不自动重试。正常pause核验checkpoint与进程退出后用--resume；检修/意外停机不冒充正常暂停。只有明确的已记录保留事务失败，可在诊断后使用--resume --finish-cleanup。

128步/8dev、最佳和终点全状态、最佳导出哈希、完整400预测/参考、训练会话耗时以及阶段收据全部审计通过后，才按精确清单释放大二进制。每套50/100各保留seed20261113的代表adapter，共6份；保留全部预测/曲线/元数据/收据及删除前账本。已删除权重不能重放；失败/暂停不精简。原模型/数据/历史失败证据不删除。磁盘预检含一个活动run及10GiB保留；只是假设当前环境的估算。

## 云端启动

先确认旧任务退出。以下入口仅本12次，不恢复旧队列：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_data_resampling_4090.sh plan &&
bash scripts/cloud/run_data_resampling_4090.sh prepare &&
bash scripts/cloud/run_data_resampling_4090.sh run
```

prepare成功为data_resampling12_prepared_not_started；plan为12训练/48阶段。使用tmux持久终端，不重复启动。

```bash
cat experiments/research_data_resampling_v1/execution_state.json
nvidia-smi
# 当前阶段日志：attempts/<active_stage>/<attempt>.stdout.log / stderr.log
# 当前训练进度：runs/<condition>/run/progress.jsonl
bash scripts/cloud/run_data_resampling_4090.sh pause
# 等paused_checkpoint_verified或paused_between_stages，确认进程退出后：
bash scripts/cloud/run_data_resampling_4090.sh run --resume
```

完成需complete_data_resampling12_audited，并核查12原始审计、48收据与六个单元及三套数据均值；不能只看state。完成后生成不含权重/原文/逐条预测的小型分析包：

```bash
bash scripts/cloud/run_data_resampling_4090.sh package
```

下载experiments/research_data_resampling_v1/dayan-data-resampling-analysis.tar.gz及.sha256。小包含完整数值曲线/摘要/审计/阶段收据和保留账本；原逐条预测留云端。package先重新审计，不重训、不覆盖已有包。

## LaMP后续

私有数据包及CPU原生预算入口见75号。拟Qwen/Mistral×BF16/NF4×三种子=12训练，但必须先核对3496条原生编码长度，并做独立长文本GPU训练/恢复探针。尚未将LaMP正式训练接入本队列，不预先宣称24GB适配成功或训练完成。通用矩阵/盲评/付费judge继续暂停。
