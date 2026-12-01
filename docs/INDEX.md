# 当前文档索引

最高优先级为所有者开题原文与最新指示；[55号研究重规划](55_research_realignment.md)覆盖旧框架、IntentTune和全历史大队列的后续目标。[17号交接](17_new_chat_handoff.md)记录事实与最新覆盖。

- 研究规划：[55](55_research_realignment.md)。模型为Qwen8B＋Mistral7B候选，主客观多维评价，不以软件框架为贡献。
- 当前8B状态：[53准备记录](53_cloud_4090_dual_8b_setup.md)、[54单条件Qwen入口](54_qwen8b_first_banking500.md)。云端尚未运行，Llama访问被拒后不再要求继续准备它；不自动执行旧队列。
- 历史LaMP科学协议：[20](20_small_sample_protocol.md)、[24](24_small_sample_peft_protocol.md)，结果23/25/31，原始完整统计保留。
- 历史辅助诊断：29/30。表层风格/复制不是主观深层风格证明。
- 历史分类证据：36本地安全功能、37/38 SMS、46/48 BANKING协议数据卡、49结果。数据覆盖/风险边界按原报告保留。
- 论文：42历史工作稿、43证据映射、44历史主表；需按55重新整合，不是新主线已完成的论文。
- 维护：40归档恢复；本次[无损整理清单](../results/research_cleanup_20261116.json)。
- 32/33/41/45/50/51/52已移出活跃规划，其原路径保留指向docs/history/replanning_20261116的完整原文。归档内相对引用沿用原文件上下文，核对original路径及SHA后阅读；不是新执行依据。
- [脚本分类索引](../scripts/README.md)区分科学核心、已完成历史调度、当前待启动入口与归档工具。

没有删除实验数据、模型、checkpoint、预测或失败证据。只公开窄范围授权示例、代码和聚合；模型访问/许可各自遵守，来源与结果不可混用。

- [56：纯文本主流模型选择与ModelScope统一部署](56_text_model_roster_and_deployment.md)：最新取消LLaVA；Qwen/Mistral/Phi资产入口，统一训练器仍待验证。

- [57：扩容后的三模型CPU兼容预检](57_cpu_model_preflight.md)：真实数据、原生模板/监督边界和meta投影检查；不加载权重、不启动训练。

- [58：数据集、环境、CPU预检完整命令](58_complete_preparation_commands.md)：当前GPU忙时可做的步骤及LaMP私有传输，新机/GPU空闲步骤分列，不启动训练。

- [59：Mistral tokenizer依赖修复](59_mistral_tokenizer_dependency_fix.md)：补SentencePiece/protobuf，不改官方分词参数；新预检进度/失败证据和显式v2报告。

- [60：Mistral显式system消息视图](60_mistral_chat_policy.md)：修复loop.last造成训练/推理目录内容不一致，保留严格检查及v2证据，云端v3待验。

- [61：三模型九条件GPU功能诊断](61_gpu_functional_probe.md)：真实train小型前后向/保存/新进程恢复/生成，显式执行，非正式成绩或队列。

- [62：九条件GPU诊断云端回报](62_gpu_probe_results.md)：功能与原收据由用户核验，峰值非正式训练，云端原文件未本地重审。

- [63：三模型BANKING500首种子正式实验协议与命令](63_research_banking_formal_protocol.md)：15次训练、27组完整生成、58阶段；独立原生训练/评价/审计，正式云端结果待执行。

- [64：Rank/Alpha与多种子扩充方案、当前进度](64_rank_alpha_multiseed_plan.md)：72次BANKING500推荐设计，包含首批15；独立扩充执行器待实现，非已启动队列。

- **当前执行入口：[65：五档Rank×五档Alpha×三精度×三模型×五种子全因子实验](65_full_factorial_banking_protocol.md)**。1125训练/3388阶段，25训练分块、r64独立探针及容量预算；替代63/64为当前方案，旧证据保留。

- **当前新批次保存策略：[66：分析证据优先保留](66_analysis_evidence_retention.md)**：训练/完整评价/原文件审计完成后逐条件释放大状态，保留全部分析证据和9套预定代表adapter；新控制器4513阶段，旧全量保留源码不变且不自动接管旧任务。

- [67：检修紧急停机后的当前训练恢复](67_maintenance_training_recovery.md)：只读验证全状态后显式一次续训；原冻结源码/收据不改，原始尾部保留，资源成本缺失标记。

- **当前队列范围：[68：Qwen375＋两基座各35的安全切换](68_reduced_backbone_queue.md)**，新操作范围445，不修改冻结科学代码和原1125 manifest；先正常暂停，再用新入口续跑。

- [69 三基座BF16 LoRA样本量补充协议与云端命令](69_sample_size_protocol.md)（45新增＋15复用，独立冻结与收据）。

- [71 样本量prepare元数据读取修复](71_sample_size_prepare_recovery.md)（CPU准备阶段KeyError:intent；更新后重新prepare，无GPU重跑）。

- [72 云端只读CPU证据分析](72_cloud_cpu_analysis.md)（原轨迹留云端，下载质量资源表、数值曲线、诊断与哈希小包）。

- [73 云端优先补充实验与本地CPU收尾](73_followup_execution.md)

- [74 Qwen真实数据重新抽样12次](74_data_resampling_protocol.md)
- [75 LaMP两基座私有数据及原生预算准备](75_lamp8b_data_preparation.md)

- [76 LaMP两基座实际输入GPU诊断](76_lamp8b_probe_protocol.md)

- [77 两基座LaMP正式12训练与完整CPU评价](77_lamp8b_campaign_protocol.md)
