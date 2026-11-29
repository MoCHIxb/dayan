# 三基座BF16 LoRA样本量补充协议 v1

2026-11-29。所有者明确授权新增样本量实验；原445组及其冻结协议、配置、脚本和数据字节不变。既往测试结果已被观察，本补充是后续固定设计，不宣称全新未见测试集的预注册确认。

## 问题与范围

在同一BANKING77 card10任务、同一训练更新预算下，比较50/100/200/500条真实训练数据的表现、优化种子稳定性和资源消耗。三个文本基座为Qwen3-8B、Mistral-7B-Instruct-v0.3和Phi-4-mini-instruct；Phi模型规模不同，不能将基座差异全部解释成架构因素。

|规模|每类训练条数|每模型种子数|三个模型总条件|新增训练|
|---|---:|---:|---:|---:|
|50|5|5|15|15|
|100|10|5|15|15|
|200|20|5|15|15|
|500|50|5|15|0，核验后复用原结果|

合计45次新增训练、15次原500条结果复用、60条结果/12个五种子单元。绝不启动旧1125矩阵或重跑445组。五个优化种子保持20261113/20261117/20261123/20261129/20261205；不是五次重新抽样数据。顺序为模型注册顺序，每模型200→100→50，各档按固定种子顺序。

## 数据与固定参数

从原 `data/processed/banking77_8b_v1/n500/train.jsonl` 按原字节取前50/100/200条；原数据已类别交错，必须分别为每类5/10/20条。新视图独立放在 `data/processed/research_sample_size_v1`。500条数据保持原目录，不复制改写。各档100条dev、400条官方test与原n500逐字节相同；1000条源记录、标签及文本不增加、不重标、不合成。构建重算近重复审核与来源清单；半成品目录保留，拒绝静默覆盖。

全部BF16（quantization=none）LoRA，r16/alpha32、dropout0.05、原各模型投影列表，lr1e-4、microbatch1、累积16、128次优化器更新，原AdamW/cosine/warmup0.05/weight_decay0.01、BF16/TF32/gradient checkpointing/native chat/assistant-only loss。输入1536、新token64，无截断。每16步完整100dev，8次评价，最低dev loss的checkpoint胜出，同值取较早步；完成128步后导出最佳适配器。

固定更新数不是固定epoch/样本曝光/监督token。50条会重复更多轮；在不同N下，轮末不满累积组也可能影响实际每步样本数。记录逐步epoch和新summary.completed_epochs；原500条epoch从其既存日志读取，不回填旧收据。没有新增早停、按test挑配方或延长训练。新训练脚本显式版本化复制旧Trainer执行算法，仅改协议/数据规模/输出及证据路径并额外记录epoch；不运行时替换旧模块。

## 500条复用与评价

先核对旧冻结manifest、输入环境/源码/数据/资产和445组完成状态。对15个BF16 r16/alpha32原run逐个验证train/test/audit/retain阶段收据，按原保留协议重审完整400预测/参考、128步/8dev、最佳checkpoint元数据及保存的哈希证据，并要求与原all_results条目完全一致。已清理的二进制不能重新重放或重新哈希；保留的分析证据与删除账本按原规则核验，不假称恢复已删除权重。

新run每个执行train→完整400test→独立审计→精简保留，45×4=180阶段。主指标Macro-F1；辅助accuracy、各类P/R/F1、最差类别召回、invalid、混淆、时间与allocated/reserved显存。与原基座零样本和固定10示例基线共享同一test；6套BF16基线也逐收据与400条预测/参考重新核验后复用，不重新生成，不纳入其他量化基线。本轮不自动新增bootstrap或显著性结论，不修改旧LaMP的原始corpus_score统计。

## 证据与磁盘

所有新run、控制文件、45份配置、复用来源清单和收据位于 `experiments/research_sample_size_v1`，旧证据不迁移。只在新run完整审计、阶段收据和保留清单落盘后按精确文件白名单删除checkpoint adapter/optimizer/scheduler/RNG二进制；每模型每新档保留seed20261113的最佳导出adapter，共9个。其他adapter导出按新协议精简。保留所有预测/参考、训练曲线、每次dev、配置、会话资源、最佳/最终trainer_state及检查点元数据、审计、删除前哈希和删除账本。失败或暂停run不精简；不递归删除目录，不清理旧模型/数据或历史run。磁盘预检保留一个活动run、9个代表adapter、45套分析证据及10GiB余量；预测为估算而非保证。

CPU计划/检查不是云端训练成功证明。GPU阶段仍仅Linux单RTX4090、全局共享旧调度互斥锁和gpu_guard，每次只允许一个模型任务。失败保存现场，不自动重试；正常pause在16步边界保存全状态，状态与进程退出均核验后才恢复。意外停机不视为正常pause，须单独诊断。首次run冻结全部新增源码、协议、配置、数据、旧输入及复用清单，期间不可修改。

## 云端指令

旧任务已完成且实际进程退出后：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_sample_size_4090.sh plan &&
bash scripts/cloud/run_sample_size_4090.sh prepare
```

plan应显示45新增/15复用/60总条件/180阶段；prepare只做CPU数据构建、模型资产/原生编码检查、原结果复核和空间预估，不下载模型、不安装包、不训练。预检通过后首次启动：

```bash
bash scripts/cloud/run_sample_size_4090.sh run
```

本实验专用暂停和正常续接：

```bash
bash scripts/cloud/run_sample_size_4090.sh pause
# 等待paused_checkpoint_verified或paused_between_stages，并核对进程退出
bash scripts/cloud/run_sample_size_4090.sh run --resume
```

不能使用旧run_research_analysis/reduced入口恢复本实验。失败不直接重试；若失败确认为已记录的清理事务，可审查后显式 `run --resume --finish-cleanup`；其余失败保留现场单独处理。

```bash
cat experiments/research_sample_size_v1/execution_state.json
nvidia-smi
```

完成以 `complete_sample_size60_audited`、45新增/15复用及完整原始证据核验为准。机器汇总 `experiments/research_sample_size_v1/results.json`，可读表 `results.md`。实验完成不等同整个课题完成；跨领域、主观评价、遗忘与深层个人风格均未因此验证。数据、预测、权重和全部实验目录仍私有，仅代码/协议及经审核聚合证据进入GitHub。
