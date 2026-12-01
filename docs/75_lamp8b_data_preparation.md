# 两基座LaMP后续：私有数据与原生长度准备

2026-12-01。当前可运行的是74号Qwen重新抽样12训练。本文件仅准备LaMP数据和CPU编码诊断，**不是正式训练或GPU适配通过**。未来拟Qwen3-8B/Mistral7B、BF16/NF4、r16/Alpha32、三个优化种子共12训练；不自动扩大Phi或恢复旧LaMP全量/平台矩阵。

## 现有真实数据

原data/processed/lamp7_bm25_k12的train_500.jsonl、dev.jsonl、test.jsonl与dataset_report.json，分别500/1500/1496条；保留原BM25-k12画像、任务请求、原参考与来源。零合成、零重检索、零标签改写。原4B训练/评价与corpus_score统计保持不变。

本地已生成独立私有包（约2.5MiB），位置：

- D:\dayan\experiments\private_transfer\dayan-lamp8b-data.tar.gz
- D:\dayan\experiments\private_transfer\dayan-lamp8b-data.tar.gz.sha256

将两文件上传/root/autodl-tmp。该包不能提交GitHub；只有repro/lamp8b_private_assets.json的字节哈希/覆盖元数据可公开。它不是整个旧LaMP实验备份。

## 云端导入与CPU检查

以下均CPU操作，可在74号分类训练时另开终端执行：它们只读取旧已完成证据及独立LaMP数据，不加载模型权重到GPU、不修改运行中的BANKING源码/输入；哈希扫描可能增加磁盘负载。import只校验/写入私有数据；已有同字节文件保留，不同字节拒绝覆盖。先验证整个包内路径、校验值与完整覆盖，再写入。

```bash
cd /root/autodl-tmp/dayan
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES="" .venv-cloud8b/bin/python scripts/prepare_lamp8b_followup.py import \
  --archive /root/autodl-tmp/dayan-lamp8b-data.tar.gz

CUDA_VISIBLE_DEVICES="" .venv-cloud8b/bin/python scripts/prepare_lamp8b_followup.py preflight \
  --output experiments/lamp8b_followup_v1/native_budget_v1.json
```

检查全部500训练/1500dev/1496test，两模型合计6992次原生编码：system合并政策与BANKING保持同版本，必须保留目标边界和原参考；不截断、不删除超长样本。输出最大sequence/prompt/target，以及1536/2048/3072/4096上下文和128/256目标上界覆盖数量。候选预算只是诊断，不会自动改变后续训练配置。

需要把native_budget_v1.json内容或文件带回，才能固定正式上下文/输出预算与独立GPU训练保存/恢复探针。即便cpu_inventory_only_gpu_unverified也仍training_ready=false，绝不直接运行旧BANKING训练脚本；CPU问题则cpu_contract_issues_gpu_blocked。输出已存在时须保留原报告，新诊断显式新文件名。

## 下一阶段必须保留的评价

完整1500 dev选模/1496 test，按原条件画像与无画像设计评价、原始BLEU/chrF等corpus_score与2000次配对bootstrap，既定语义/风格/复制诊断按原算法复用。不能用分类F1替代生成或个人风格证据，也不能把共享适配器写成逐用户模型。具体配对比较、生成/训练预算、BERTScore资源与本地CPU统计分工需要在新协议中先固定；本文件不虚构已完成的训练runner或分数。
