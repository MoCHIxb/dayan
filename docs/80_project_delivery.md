# 项目交付状态与证据索引

日期：2026-12-04。当前状态：已完成既定实验、完整评价、综合分析和结题报告研究报告修订稿，等待所有者审阅身份信息与最终文字。不等同于已完成所有开题展望、主观评价或正式开源发行。

## 交付物

|内容|位置|状态|
|---|---|---|
|结果综合解读|docs/78_completed_experiment_analysis.md|已完成，含负结果与边界|
|研究报告主体|docs/70_project_report_draft.md|研究报告修订稿，6章/12表/6图|
|本地报告PDF|outputs/project_report_v3/report.pdf|24页、逐页检查|
|可独立编译源码|outputs/project_report_v3/project_report_source_v3.zip|原模板class/LICENSE保留，解压目录编译通过|
|低资源适配指南|docs/79_low_resource_adaptation_guide.md|查看结果与新复现分开；无自动新训练|
|LaMP公开机器聚合|results/lamp8b_campaign_results.json|质量/资源/风格/复制/分层与逐种子区间，不含原文|
|全项目机器聚合|results/completed_research_summary.json|BANKING网格、样本量、重抽样、提示统计与轻量参照|
|交付机器清单|results/project_delivery.json|结果/报告/源码/QA的哈希和实际状态|

GitHub维护报告Markdown、代码、协议、指南和聚合；PDF与源码zip在本地交付，不将outputs或原始模板zip推送到仓库。原v1/v2报告和修改前快照留在本地，没有覆盖或删除。

## 核验摘要

- 当前云端主线514次唯一训练：445主体＋45新增样本量＋12数据重抽样＋12 LaMP；15次500条复用不重复计数。旧4B、范围外8次和功能探针不混入。
- LaMP完整12训练、32×1496测试、12×1500独立开发损失及68GPU收据已核验；54CPU收据/结果与最终文件一致，18项原始corpus_score配对bootstrap各2000次。
- LaMP私有final_results.json SHA256：eb458ead7a0b3612b5d73d9c5ce7b7396465382f01076c182731e7b07f705b98；私有下载包SHA256：5c84c00b519c92f351f1b0126c54949c72a976e1b1651a3e2e43ece20af97633。
- BANKING为云端原保留文件审计＋本地导出复核，490条主/规模曲线及含复用517套指标重算；数据抽样另12条。不是本地重读全部云端原件，也不能重放已精简权重。
- 270项CPU回归通过。新增聚合导出器直接对54真实收据、各结果及原最终文件交叉检查；不执行模型或重新bootstrap。
- PDF24页无空白/缺字/overfull；12表和6幅矢量图逐页检查，原class字节相同。存在少量underfull与系统字体提示，不是内容溢出；跨系统排版依赖中文字体。

## 私有证据保持位置

- 下载包：experiments/private_transfer/dayan-lamp8b-gpu-evidence.tar.gz及.sha256。
- 本轮完整原CPU结果：experiments/lamp8b_local_evaluation_v1/final_results.json；54收据、每任务原结果/命令/日志及原GPU导入树均保留。
- 导入核验：experiments/private_transfer/lamp8b_import_review_20261203。
- BANKING/样本量：experiments/private_transfer/cloud_analysis_review_20261201，以及原下载汇总和补充包。
- 提示统计与数据抽样：experiments/private_transfer/followup_statistics_review_20261201、resampling_review_20261201。
- 修改前文档：experiments/private_transfer/report_revision_20261203；旧PDF/源码outputs/project_report_v1保留。

这些路径不公开。云端大文件没有因本次收尾被删除；小分析包不是checkpoint/adapter备份。释放服务器前，所有者可另行决定需要完整备份哪些原件，不能把小包等同可继续训练的全状态。

## 需要所有者处理或仍暂缓

1. 封面项目成员、学号、院系专业、指导教师留空，需要真实信息；报告文字需所有者与指导教师最终审阅。
2. 代码许可证仍未指定，仓库可以正式维护，但不能声称已完成许可意义上的开源发行。
3. 主观风格盲评、付费强模型、通用能力矩阵按此前指示暂缓，报告明确没有相应成绩。不为结题自动增加训练或恢复旧队列。
4. 新外部任务/真实个人案例、用户研究、事实正确与无遗忘属于后续独立研究，不把现有两个任务结果外推为普遍保证。
