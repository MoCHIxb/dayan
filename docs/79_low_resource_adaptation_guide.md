# 低资源适配实践与复现指南

日期：2026-12-03。适用范围为本项目已测的LaMP-7生成及BANKING77 card10分类，不是通用最优配置。当前主线514次云端训练及本轮LaMP54项评价已完成；下面区分查看结果与新复现，不能重复接管已完成目录。

## 先决定是否需要微调

1. 明确输入、输出格式、评价标准和实际显存预算。分类先比较轻量分类器、零样本和训练集选取的多套few-shot；不要以弱提示衬托微调。
2. 只使用本人或获授权的真实材料，保留来源与标签。分类输出可统一为label JSON，但不合成问题、答案或安全理由。
3. 训练、开发和测试分开；同一任务的参数对照共享划分，按分组/重复检查防止可见泄漏。50条训练不等于50条总标注预算：本项目LaMP还使用1500条有标签dev，BANKING使用100条。
4. 先尝试50/100/200条，再根据dev和业务成本决定是否增加到500；非常小的训练集应检查多套真实抽样，不只换优化种子。

## 选择配方：实测支持的起点

|选择|当前证据|使用时的限制|
|---|---|---|
|BF16 LoRA|24GB 4090完成三个文本基座及两基座生成任务|本项目测到的峰值不保证更长上下文/更大batch也能放下|
|NF4 QLoRA|BANKING共同配置显存节省约26%–61%；LaMP约35%/60%|训练更慢；量化与BF16不是已证等效，Mistral生成有种子异质性|
|int8主干PEFT|BANKING完整共同条件已测|并非普遍比BF16/NF4折中更优；Phi零样本存在格式异常|
|r16、Alpha32|跨基座和跨任务共同参照|是比较起点而非全局最优；Qwen完整网格显示需要联合考察r与alpha/r|
|r4–64、Alpha8–128|Qwen完成5×5×3精度×5优化种子|另外两模型仅7个预定锚点，不具有等量搜索覆盖|

普通LoRA缩放是alpha/r。保持Alpha而改变Rank同时改变容量与缩放；解释Rank趋势时同时查看固定alpha/r的结果。模块注入为Qwen/Mistral七投影与Phi融合投影，不是已验证“注意力层最佳”。

## 读取已完成结果：不启动模型

```powershell
cd D:\dayan
Get-Content experiments/lamp8b_local_evaluation_v1/execution_state.json
Get-FileHash experiments/lamp8b_local_evaluation_v1/final_results.json -Algorithm SHA256
$env:PYTHONPATH='src;scripts'
.venv/Scripts/python.exe scripts/summarize_completed_research.py
```

最后一条只核查54收据并从现有文件导出聚合，不训练、不生成、不重新执行bootstrap，需要本地私有结果齐全。公开仓库的results/lamp8b_campaign_results.json及completed_research_summary.json可直接阅读，不需要下载模型。仅Git clone不能复现私有实验分数，因为原始语料、预测及权重不在公开库存中。

## 新环境独立复现的顺序

只在确需独立复现、具有合法数据和足够预算时启动；当前收尾不执行这些命令。服务器由使用者自行操作，不需要向仓库提供SSH密码或令牌。

1. 固定Git版本，按53/56/58号准备环境和官方SHA模型资产；ModelScope仅作下载候选，资产验收不是训练就绪证明。保留官方许可与依赖清单。
2. 按46/48/69或75/77号导入真实数据、核对来源SHA、完整覆盖和嵌套关系。不能仅调整路径就将其他领域数据称为同一协议复现。
3. 按57/60/61/76号检查原生聊天模板、助手监督边界、无截断以及GPU前后向/全状态保存恢复。诊断用train，不用test，不合成padding样本。
4. 对新的独立输出和协议版本，先plan/prepare，再显式run；不要在旧冻结manifest/已完成目录上改参数启动。现有入口列在下表，详细参数以对应协议为准。

|任务|入口|协议|完成状态|
|---|---|---|---|
|三基座主体缩减范围|scripts/cloud/run_reduced_backbones.sh|65/66/68|445训练已完成|
|三基座BF16样本量|scripts/cloud/run_sample_size_4090.sh|69/71|45新增＋15复用已完成|
|提示与统计补充|scripts/run_research_followup.py|73|6推理及24项本地统计已完成|
|Qwen真实数据抽样|scripts/run_research_data_resampling.py|74|12训练已完成|
|LaMP正式两基座|scripts/cloud/run_lamp8b_campaign.sh|77|12训练及完整CPU评价已完成|
|LaMP本地评价|scripts/analyze_lamp8b_campaign.py|77|54项已完成，不重复run|
|BANKING只读审计|scripts/cloud/analyze_evidence_cpu.sh|72|云端审计与本地导出复核完成|

可先查看有限计划，例如：

```bash
cd /root/autodl-tmp/dayan
bash scripts/cloud/run_lamp8b_campaign.sh plan
bash scripts/cloud/run_reduced_backbones.sh plan --scope all
```

plan不执行GPU。现有runner中的输出目录是冻结的，新的模型或实验必须独立版本化，不能删旧目录来绕过保护。

## 评价与采用模型

- 训练跑满128更新，每16步完整dev，按原dev loss选最佳；保留终点128及选择来源。test只用于评价，不回头按最高test挑checkpoint。
- 分类用严格JSON/白名单与Macro-F1，保留无效输出和低召回类别。Phi int8异常不通过宽松解析事后抬分。
- 生成用完整1496条BLEU/chrF/ROUGE/BERTScore、复制、表层风格与失败分层。BLEU/chrF原配对bootstrap每项2000次重算corpus_score，不改成句分均值；不把三个种子拼成4488条独立测试样本。
- 同时看均值、种子SD和逐比较名义区间，明确没有多重比较校正。跨0不是等效；复制率、BERTScore不是事实正确率；PPL不跨分词器排名。
- 显存使用allocated/reserved进程峰值，时间注明是否含加载、dev、生成和后处理。检修恢复成本不完整的旧Qwen条件排除于完整成本比较。
- 达到输出上限、个别样本退步、非常小训练集负结果都需要保留。若业务不能容忍这些风险，采用强提示、轻量分类器或回退机制，不以一次最好分替代采用标准。

## 暂停、归档与发布

正常暂停等待保存边界及进程退出；原始bootstrap没有任意迭代保存，关机前需等待当前完整统计项结束。异常保留现场，诊断后才显式恢复，不无限重试。

本轮不删除任何云端原件。私有分析小包不是模型备份；若要释放服务器，先单独备份仍需要的adapter、tokenizer/模型版本与SHA、checkpoint和原始收据。BANKING已有删除账本必须保留，不能宣称可重放全部精简权重。

仓库只维护代码、配置、聚合证据和先前明确授权的12份text_safety JSONL。LaMP/SMS/BANKING原文、逐条预测、模型、私有包和密钥不推送；公开代码许可证仍待所有者决定。项目成员/学号/指导教师留待本人填写，不自动补造。
