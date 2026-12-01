# 两基座LaMP正式12训练：云端GPU与本地完整评价

2026-12-01。所有者终端回报四组LaMP实际输入诊断及verify均通过：Qwen BF16/NF4 allocated峰值17.05/9.93 GiB，Mistral14.57/6.63 GiB。本地尚未导入这四份原诊断文件；新prepare会在云端重新检查全部原输入、receipt、全状态哈希和生成证据，不能只凭状态跳过。旧76号/探针代码与已完成实验保持原字节。

## 固定科学矩阵

Qwen3-8B、Mistral-7B × BF16 LoRA/NF4 QLoRA × 优化种子20261113/20261117/20261123，共12训练。r16/Alpha32、dropout0.05、原模型七投影；500真实LaMP BM25-k12训练记录，原1500 dev/1496 test。数据从原四文件精确复制，train_500只改文件名为train，零重检索/合成/裁样本/改标签。

原生chat与assistant目标mask沿用已验证policy。max_length1536/max_new_tokens128，不截断；已收到完整原生预算最大完整序列801、最大prompt+128为905/862。新8B与旧4B max_length768及模板/平台的差异披露，不作模型大小单因素推断。去画像条件逐字节继承旧evaluate_generation.without_profile的任务提取与提示定义，再使用各模型原生模板；它是整个条件的比较，不冒充只改变历史文字的纯因果效应。

128个更新，microbatch1/梯度累积16、AdamW权重衰减0.01、lr1e-4、cosine/warmup0.05、BF16/TF32、gradient checkpointing。每16步完整1500 dev并保存，8次完整评价，以最早最低Trainer eval_loss选最佳；仍训练至128，不用test/BERTScore改选。Trainer eval_loss是样本响应token均值再平均，选中模型另做完整1500 token加权NLL/PPL，不反向改选。不同基座tokenizer的PPL不直接用于横向排名；相同更新数也不是相同token/FLOPs，固定共同配方不等于每基座已调至最优。按原checkpoint保存恢复算法核对optimizer/scheduler/RNG全状态，失败不自动重试。

## GPU68阶段

- 同精度基座8组生成：两模型×两精度×画像/无画像。
- 12训练，各自画像/无画像24组完整1496生成。
- 12个选中adapter完整1500 dev token加权NLL/PPL。
- 12个独立完整状态/选择/预测ID-参考/原始BLEU-chrF-ROUGE/风格MAE/生成token上限/累计成本审计。

共68训练/生成/dev/审计阶段。串行一个GPU工作进程；原单卡pipeline锁/GPU guard，显式run才执行。每条件1496完整生成后才响应调度暂停，不切掉test；训练在16步全状态边界暂停。初始化竞态可能完成当前训练，必须以状态和进程退出核对。无周期任务、旧队列或付费评价。原始样本/预测仍私有。

逐条件单进程greedy生成、cache开启、batch1，记录实际生成token与达到128上限的数量；它不是纯核函数延迟基准。所有模型/模板/数据/代码/配置与检查点/adapter哈希绑定。NF4含训练准备引起的非量化层精度等配方因素，不解释为单一4bit数值因果。

## 存储策略

Trainer save_total_limit=2，保留最佳/最近完整状态（可能同一步）及12份选中adapter；不全量保留8次保存点，也不自动删除历史或新run二进制。磁盘guard按未完成run可训练参数×52bytes、一个活动run额外余量、10GiB保留及1GiB元数据估计，实际当前free必须通过。峰值临时保存可能额外占用，不保证估算。当前不自动精简检查点，先保证完整审计及后续CPU追溯；如需释放空间另按明确核验清单处理。

export只打包metadata、完整数值曲线、12累计会话来源JSON、32完整预测、12dev逐条loss、68收据/输入清单；不含模型/adapter权重或optimizer大文件，下载远小于完整轨迹。全部云端原件保留。

## 云端指令

旧任务已结束后：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_lamp8b_campaign.sh plan &&
bash scripts/cloud/run_lamp8b_campaign.sh prepare &&
bash scripts/cloud/run_lamp8b_campaign.sh run
```

prepare应为lamp12_campaign_prepared_not_started，CPU核验不是正式训练。plan应显示12训练/32生成/12完整dev/68阶段。请用tmux持久终端运行，生成任务明显长于BANKING短标签，不以GPU暂时低利用率断言停滞。

```bash
cat experiments/lamp8b_campaign_v1/execution_state.json
nvidia-smi
# 暂停及正常续接：
bash scripts/cloud/run_lamp8b_campaign.sh pause
# 等paused_checkpoint_verified或paused_between_stages，并确认进程退出：
bash scripts/cloud/run_lamp8b_campaign.sh run --resume
```

异常停机/失败不直接--resume重试，不删除partial或改运行源码；保留后诊断。完成GPU阶段为complete_lamp8b_gpu_evidence_cpu_pending，绝不是整轮评价完成。之后：

```bash
bash scripts/cloud/run_lamp8b_campaign.sh package
```

下载experiments/lamp8b_campaign_v1/dayan-lamp8b-gpu-evidence.tar.gz及.sha256，放回本地experiments/private_transfer。package会再核验真实原文件，已有包不覆盖。

## 本地CPU完整评价54项

本地已有离线roberta-large缓存（snapshot722cf37b1afa9454edce342e7895e588b6ff1d59）；正式CPU运行会对缓存权重/tokenizer、BERTScore源码与rescale表逐项绑定，不自动下载或加载本地Qwen。

每个12run沿用原bertscore_eval.py（roberta-large、参考IDF、rescale、batch32、2000 bootstrap/seed20251206）、analyze_predictions.py完整错误分层、原精确复制诊断（43/1453）和paired_bootstrap.py原四条件2×2语料级统计，共48项；NF4每种子再对同模型BF16有画像用原paired_adapter_comparison.py，共6项，总54。BLEU/chrF每次重采样仍调用原corpus_score，不用句分数平均替代。所有原脚本与20/24源文件SHA已固定，旧结果不重算/覆盖。

```powershell
cd D:\dayan
& .venv/Scripts/python.exe scripts/analyze_lamp8b_campaign.py plan
& .venv/Scripts/python.exe scripts/analyze_lamp8b_campaign.py run --input experiments/private_transfer/dayan-lamp8b-gpu-evidence.tar.gz --output experiments/lamp8b_local_evaluation_v1
```

CUDA_VISIBLE_DEVICES强制为空，只有本地CPU。导入检查小包逐成员哈希、32原预测ID/参考及完整corpus指标、12全曲线/最佳和最终checkpoint元数据、1500dev/累计会话文件；权重/optimizer未下载，不冒称本地重放。每个原统计任务可能较慢，日志在output/attempts/<job>/<attempt>/stdout.log和stderr.log。

```powershell
& .venv/Scripts/python.exe scripts/analyze_lamp8b_campaign.py pause --output experiments/lamp8b_local_evaluation_v1
# 当前完整统计任务结束、状态paused_between_cpu_jobs且进程退出后：
& .venv/Scripts/python.exe scripts/analyze_lamp8b_campaign.py run --input experiments/private_transfer/dayan-lamp8b-gpu-evidence.tar.gz --output experiments/lamp8b_local_evaluation_v1 --resume
```

失败保留attempt，默认不重试；诊断确认后显式--resume --retry-failed仅以新attempt重做失败的一项，原半成品和日志不覆盖。已完成统计按收据跳过。不要在CPU原bootstrap中途关机后假称2000完成；原统计程序不支持任意迭代续接，本入口也不伪造。

最终complete_lamp8b12_full_evaluation_audited需全部54收据和GPU证据通过；final_results.json包含完整原CPU结果和三种子语义汇总。名义区间未校正多重比较，跨0不是等效；不把三个种子×1496当独立测试样本。BERTScore/表层风格/复制不证明深层个人风格、事实正确或无遗忘；不虚构主观评分。整个课题的论文/复现指南整理仍与单轮评价完成分开。
