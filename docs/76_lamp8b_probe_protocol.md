# LaMP两基座实际输入GPU诊断与下一批研究设置

2026-12-01。已收到12次Qwen数据重新抽样分析包与native_budget_v1.json。本地复核结果记录于私有experiments/private_transfer/resampling_review_20261201/analysis.md。12次训练/48阶段/完整128步及8次dev曲线一致，18个派生JSONL原字节重构哈希匹配；元数据另按Linux LF传输核对。导出不含原逐条预测/检查点状态，不能声称本地重读了这些原文件。

三套新数据各自的100条平均分均高于50条：数据种子20261203为88.24→91.02，20261207为84.56→86.89，20261211为90.50→91.36。50/100的三套均值平均为87.77/89.76，数据集均值SD为3.00/2.49个百分点。三套都来自原500候选池，同时改变条目和顺序；只有两优化种子，不确诊旧异常根因或给出总体样本复杂度规律。20261207的50条均值低于zero-shot85.76，所有12次无效输出为0。应诚实报告“少量数据不保证提升”，不挑掉负结果。

## 原生长度与预算

已收到完整Qwen/Mistral各500训练/1500dev/1496test，无issues。Qwen最大sequence为训练589/dev643/test801，最大prompt777、target96；Mistral分别633/702/801，最大prompt734、target91。四个原数据哈希与本地清单相同，来源关联与上轮云端完整审计一致。只满足CPU编码契约，非GPU通过。

新候选固定max_length1536、max_new_tokens128；最大prompt+128为905/862，全部完整监督序列≤801、参考目标≤96，均在预算内，不截断或删除。旧4B max_length768含历史处理差异，新8B原生模板/无截断条件单独披露，不把跨模型/规模差异解释为纯参数规模效果。参考较短不保证生成必定早于128结束，正式评价应记录触顶输出。

## 四组有限诊断

Qwen3-8B、Mistral-7B各BF16/NF4，r16/Alpha32。只从原500训练选各自原生完整序列最长的两条（同长度按ID排序），不合成padding样本、不训练dev/test。实际长度输入比BANKING更长，不制造3072/4096假输入。

每组为独立进程诊断step1后保存adapter、optimizer、scheduler、Torch CPU/CUDA RNG、Python/NumPy RNG及trainer state；新进程从全状态恢复，确认optimizer到step2、loss与梯度有限，再用真实训练prompt greedy生成最多128，开启生成cache。优化器/保存恢复流程沿用既有探针，diagnostic只累积两条，不冒充正式累积16或无中断数值等价检验。保留全部诊断证据，不自动删除或重试。

初始绑定已完成CPU报告字节SHA、四文件数据、模型锁与资产回执、native模板/加载/运行器及包版本，并重哈希旧已保留原文件；worker逐模型核对官方模型资产，重新编码全部500训练确认最大长度再选两条。GPU串行，共享pipeline锁和GPU guard；仅显式run --execute执行。失败保存phase日志，已有目录不被重试覆盖。功能诊断不替代完整1496测试或全1500 dev成功。

## 云端指令

确认12次分类任务已退出，先更新Git。保留云端原native_budget_v1.json路径不变：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/gpu_probe_lamp8b.sh plan &&
bash scripts/cloud/gpu_probe_lamp8b.sh run --execute &&
bash scripts/cloud/gpu_probe_lamp8b.sh verify
```

run默认4组/8个短进程，不是正式12训练。plan或run缺--execute只打印不加载模型。初始预计保留10GiB＋每组2GiB空间，需要约18GiB空余；是估算，不删除旧文件。旧原文件哈希扫描可能读取数十GB，属CPU/I/O校验，不是重复训练。

成功run标记selected_lamp_gpu_diagnostics_complete_not_formal_training；verify逐组重核验step1七类必需状态、两次loss、生成哈希/预算及源码输入，输出four_lamp_diagnostic_receipts_verified_not_formal_training和四组allocated GiB。training_ready仍false，意思是“正式队列未执行”，不是诊断报错。

```bash
cat experiments/lamp8b_followup_v1/gpu_probe_v1/execution_state.json
nvidia-smi
# 日志：gpu_probe_v1/<model>_<mode>/train.stderr.log 或 restore.stderr.log
```

把verify输出及必要失败日志带回。若一组失败，停止，保留现场再诊断；不要换精度、裁数据、改运行脚本或重试已有目录。全部成功后使用verify复查，不再次run覆盖已有目录。

## 正式实验下一阶段

拟两模型×BF16/NF4×三优化种子20261113/20261117/20261123=12训练，500真实记录、128更新、每16步完整1500 dev选择、完整1496 test。正式生成需同精度基座及适配器画像/无画像对照，所有既定语义/风格/复制/错误分层评价及原始corpus_score2000配对bootstrap必须先在新协议固定，不替换旧4B结果。该正式runner仍待四组真实探针通过与完整评价协议落盘，当前入口不会自动进入12训练。

Phi保留分类跨基座证据，不擅自扩大LaMP预算。原LaMP数据/算法/20/24、全部旧模型及失败证据保持；盲评/付费judge/大规模通用能力矩阵继续暂停。开发者仓库和结题报告为交付，不恢复商业GUI/通用框架路线。
