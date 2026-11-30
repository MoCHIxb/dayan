# 样本量实验prepare元数据读取修复

2026-11-30。所有者在f490cd4运行plan成功，prepare在source_rows读取第一条intent时发生KeyError；该位置早于新数据目录创建和配置生成，更早于训练启动。本次失败不需要删除目录、恢复checkpoint或使用run --resume。

原因是既存verify_prepared为了训练安全，返回仅含id/source_group/messages的规范化记录，故不再具有原始JSONL的intent/provenance。新样本量构建器错误地把该返回值当原始元数据。修复仅在独立research_sample_size.py中：先用原验证器审核数据/manifest，再从已审核JSONL读取原始记录，以检查类别平衡和保留来源元信息；新视图复核采用相同方式。原验证器、445组冻结代码、69号科学协议、样本/标签/划分/更新预算均不变。

新增回归使用真实verify_prepared和正式消息结构，验证其确实丢弃附加字段，而构建器仍能生成精确嵌套原字节视图并拒绝篡改。另在临时目录使用本地已有真实BANKING77 n500记录完成50/100/200条CPU构建与复核，dev100/test400完整相同；匹配原repro数据哈希，正式数据没有写入或修改，无模型/GPU执行。云端修复后的prepare仍须所有者实际运行，不将本地CPU成功当作云端通过。

更新与重新准备：

```bash
cd /root/autodl-tmp/dayan &&
git -c http.version=HTTP/1.1 pull --ff-only &&
bash scripts/cloud/run_sample_size_4090.sh prepare
```

只有prepare完成且明确通过新数据、旧15组/6基线、环境、空间核验之后，首次启动：

```bash
bash scripts/cloud/run_sample_size_4090.sh run
```

该修复不放宽失败重试保护或覆盖已有数据。如果实际环境与本次堆栈不同、存在其他半成品或新报错，应保留新的输出诊断，不删除旧证据、不循环重试。原失败粘贴与来源哈希私有保留在experiments/maintenance_20261130。
