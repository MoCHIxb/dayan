# 运行中缩减横向比较：Qwen375＋两基座各35

2026-11-26，所有者同意保留Qwen详细研究、其他基座只做7配方×5种子验证，要求更新脚本并明确何时切换。新操作调度入口scripts/cloud/run_reduced_backbones.sh；当前目标445次而非1125次，未选择的680条件延后，不标记为失败，不删除任何数据/结果。

科学输入与native训练/评价/审计/清理代码、原1125条件manifest及收据全部保持字节不变；新脚本只从原manifest选择条件，复用已通过收据，不重训Qwen。独立scope_reduction_v1/manifest.json记录所有者授权的新条件清单、原inputs摘要、新范围配置和新调度器SHA，第一次使用后不可静默改变。不会按test挑选配置或种子。

## 当前范围

Qwen3-8B仍375次完整5Rank×5Alpha×3精度×5seed。Mistral7B、Phi4mini分别：BF16 r8a16/r16a16/r16a32/r16a64/r32a64，NF4 r16a32，int8 r16a32，共7配方×原5seed=35。总375+35+35=445训练，对应1793阶段（已完成基线/收据复用）。论文边界改为Qwen详细响应面、另两基座代表条件验证，不声称三者等深度网格研究或全1125完成。

## 何时停止旧进程

现在就可以安全暂停，不必等Qwen全部结束。另开终端：

```bash
cd /root/autodl-tmp/dayan
bash scripts/cloud/run_research_analysis.sh pause
cat experiments/research_banking_analysis_v1/execution_state.json
nvidia-smi
```

不是kill/Ctrl+C。等待paused_between_stages或paused_checkpoint_verified并确认旧主命令已返回/旧worker退出；仅GPU空闲不足以证明CPU审计退出。训练通常下一个16步边界保存；生成完成当前400条，审计/清理完成当前阶段后停。启动竞态可能完成当前训练后停。暂停请求返回不等于已保存，不在暂停完成前pull或开启第二个run。

## 更新并开启新进程

旧进程已正常退出后：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_reduced_backbones.sh plan --scope all
```

确认plan为445训练/1793阶段，再执行：

```bash
bash scripts/cloud/run_reduced_backbones.sh run --scope all --resume
```

正常暂停状态含checkpoint时，新入口自动取该路径并按原输入/收据完整核验后续训；不把running/failed伪造成paused，也不自动重试失败。不需要重新prepare、重下模型或重跑probe，原资产与探针仍会复核。

--scope all将先补完Qwen剩余条件，再只跑Mistral35和Phi35，全部选中范围结束后退出。以后继续、暂停后重启仍用本新入口，勿重新启动旧无过滤的全量run。

如果希望Qwen结束后先分析、暂不进入两个比较模型，可选择：

```bash
bash scripts/cloud/run_reduced_backbones.sh run --scope qwen --resume
# Qwen选中范围全部完成后进程自动退出。另行启动比较部分：
bash scripts/cloud/run_reduced_backbones.sh run --scope comparators --resume
```

## 状态与完成

原execution_state.json继续记录当前阶段；selected_trainings会按本次scope为445/375/70。原global manifest仍1125，原progress_summary可显示全局未完成，这是保留历史来源的正常现象，不是缩减队列失败。新的最终结果/完成状态在：

- experiments/research_banking_analysis_v1/scope_reduction_v1/all_results.json（445次，scope all完成时）
- 同目录qwen_results.json或comparators_results.json（分别运行scope时）
- 同目录execution_state.json，状态complete_reduced_scope_analysis_evidence_verified，包含scope及target_trainings。

新汇总仍先调用原收据验证和分析证据复审，再过滤/分组当前scope；检修中断条件原time/peak成本缺失限定继续适用。原始文本、预测、权重、结果证据私有；只公开代码/配置和聚合证据。

本地199项CPU测试运行，其中5项按环境条件跳过；新4项检验445/375/70数量、7配方5seed覆盖、与原命令完全一致、操作范围冻结和正常暂停自动checkpoint续接。未远程暂停、未本地启动GPU，云端实际切换成功仍待所有者输出。
