# 当前状态：已完成实验，结果交付（2026-12-03）

新增summarize_completed_research.py仅核验既有54项收据并导出聚合、可读解释，不训练、不重做统计。查看docs/78、79、80与results/project_delivery.json。旧实验入口均保留用于追溯；以下原条目中的“当前/待运行”是历史状态，不是重新启动授权。

## 历史脚本说明（原内容保留）

# 脚本用途与当前运行边界

当前研究方案为docs/55_research_realignment.md，不以开发软件框架为目标。这里的分类是导航，不改变冻结源码或授权GPU执行。

- 科学核心保留：train_qwen_lora.py、model加载/数据实现、evaluate_generation.py、evaluate_full_dev.py、bertscore_eval.py、paired_bootstrap.py、paired_adapter_comparison.py及风格/内容诊断。旧20/24等收据按其原版本核对。
- 真实数据构建/核验保留：prepare_lamp7.py、build_banking77.py、verify_banking77.py、SMS及安全构建/核验；不扩充安全/VLM来源，不合成。
- Qwen8单条件入口保留但先不运行：run_qwen8b_banking500.py及cloud/run_qwen8b_banking500.sh。它只支持Qwen BF16当前条件，不支持Mistral或全部量化矩阵。
- 云端资产工具：deploy_research_models.py提供三模型ModelScope候选/官方SHA锁；Mistral单轮消息视图和原生目标mask已经CPUv3及GPU诊断核验，不改官方模板或原始数据。
- 已完成历史调度/旧方案，不自行重启：run_small_sample_sequence.py、run_peft_sequence.py、run_quantization_sequence.py、run_confirmation_sequence.py、run_cloud_comparison.py、run_intenttune_3090.py、resume_small_sample_evaluation.py。保留原路径以免破坏冻结证据及调用依赖。
- 历史SMS4090准备/导出：prepare_cloud_sms.py、check_cloud_sms_assets.py、download_cloud_models.py、export_cloud_inputs.py；不是当前研究自动队列。
- 归档：旧prepare_blind_review.py、analyze_blind_review.py已作为完整原字节.py.txt保存于docs/history/replanning_20261116，不是可直接运行的新主观评价协议。未来若采用人评，先按55固定新的真实抽样与评分安排，不伪造分数。
- 发布/维护：audit_publication.py、restore_workspace_archive.py及聚合导出保留，不改原数据许可与公开范围。

其余脚本保留为历史分析实现。未删除模型/数据/逐条预测/统计，也未为了清爽而移动训练/评价核心。一次一个云端GPU过程，失败留证、无自动重试；本地仅CPU检查。

- 正式首批：cloud/run_research_banking.sh → run_research_banking.py，独立train_research_adapter.py/evaluate_research_adapter.py/audit_research_banking.py；configs/research_banking_v1的15配置，详见63号。plan默认不执行，check为CPU/字节核验，run才显式启动有限GPU批次；不复用诊断adapter。

- 最新所有者指示：cloud/run_research_grid.sh → run_research_grid.py，独立research_grid.py/train_research_grid.py/evaluate_research_grid.py/audit_research_grid.py/gpu_probe_grid.py；五档Rank×五档Alpha×三精度×三模型×五种子（1125训练）。当前用65号与configs/research_banking_v2/grid.json；旧15次入口和旧GPU诊断源码保持原字节，不再作为新实验起步队列。新prepare/check为CPU；probe/run在云端显式执行，空间不足停止，不删证据。

- 当前新批次推荐cloud/run_research_analysis.sh，独立run_research_analysis.py与compact_research_grid.py；复用原v2科学训练/评价/数据和r64探针，逐条件完整审计后仅清理登记二进制，精确保留预测/元数据/曲线/收据/9代表adapter。旧full-retention manifest存在即拒绝自动迁移，旧训练/诊断源码未修改。详见66号。

- 检修恢复：recover_research_maintenance.py默认只读；所有者确认检修并授权后--execute一次性恢复当前train，保存原进度尾部与异常证据后衔接原队列。详见67号，不用于自动重试任意失败。

- 最新范围调度：cloud/run_reduced_backbones.sh，--scope all/qwen/comparators分别445/375/70。只选择原条件、复用原命令与有效收据；正常暂停后自动核验checkpoint，不修改原科学脚本或旧manifest。见68号。

- `cloud/run_sample_size_4090.sh`：独立BF16 r16/alpha32三基座样本量补充；plan/prepare/check/run/pause/report，新增45组并验证复用15组500条；正常暂停后 `run --resume`。见docs/69_sample_size_protocol.md。

- `cloud/analyze_evidence_cpu.sh`：主体与补充实验完成后的独立CPU审计/分析；导出数值曲线、质量资源表、异常计数及哈希小包，不加载模型、不更改旧证据，见docs/72_cloud_cpu_analysis.md。
