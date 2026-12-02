# 前缀缓存复用仿真与诊断工具

针对**自部署大模型推理服务**的提示词前缀复用（prefix caching / radix cache）问题，
用纯 Python 仿真替代真实推理引擎、GPU 显存 KV 缓存和请求路由，按**真实 BPE 子词粒度**
切块，回答四个问题：

1. 给定一份真实格式的请求日志，每台机器上每个请求能复用多少前缀、首字延迟（TTFT）多少、
   显存里缓存了哪些前缀；
2. 命中率为什么低——具体到**哪个调用方、在提示词哪个位置、放了什么会变的内容**，
   以及每一类原因造成多少 token 损失；
3. 把会变内容挪到后面、工具列表固定顺序、按前缀路由到同一台机器、加大缓存，
   每种改法各推演一遍，比较命中率、TTFT 和机器负载是否均衡；
4. 给每个调用方一份改写建议：改哪几行、能拿回多少命中率。

诊断只依赖**线报文本**（`messages` 内容），不依赖造数时埋的标注，因此同一套代码
可以直接接真实网关日志。`_segments` 等下划线字段仅用于可视化和验收对照。

## 目录结构

```
prefix_cache_sim/
  tokenizer.py            确定性 BPE（预分词 + 增量合并训练，无需外部依赖）
  wire.py                 统一的缓存 key 线报序列化（所有组件共用）
  generator/
    catalog.py            14 个调用方目录 + 10 类缺陷(F1..F10)埋点定义
    traffic.py            造数：分段渲染请求、早晚高峰泊松到达、3 天流量
  engine/
    cache.py              每 GPU 块级前缀树 KV 缓存（LRU 淘汰、子树回收）
    router.py             随机/轮询/调用方/前缀亲和 四种路由（FNV 哈希）
    simulator.py          离散事件仿真：排队 + 缓存读 + prefill → TTFT
    metrics.py            整体/分调用方/时间序列指标
  diagnose/
    patterns.py           线报正则模式库（头部缺陷、工具块、历史区）
    transforms.py         线报级改法转换器（后移/排序/固定截断）
    diagnose.py           检测 + 反事实仿真损失归因
    scenarios.py          8 个改法场景 S0..S7
    advice.py             分调用方改写建议
    pipeline.py           端到端流水线与产物落盘
  web/                    Flask + 原生 SVG 看板（无前端构建依赖）
tests/                    28 个 pytest 验收测试
data/                     生成的日志与结果（与代码目录隔离）
```

## 快速开始

```bash
# 1. 造数 + 全量仿真 + 诊断 + 改法推演（3 天流量，2 GPU）
python3 -m prefix_cache_sim.cli run --data-dir data --days 3 --gpus 2

# 2. 启动看板
python3 -m prefix_cache_sim.cli web --data-dir data --port 8000
# 浏览器打开 http://127.0.0.1:8000

# 3. 跑验收测试
python3 -m pytest tests/ -q
```

## 埋入的 10 类缺陷（与诊断结果一一对应）

| 编号 | key | 含义 | 受害调用方（示例） |
|---|---|---|---|
| F1 | leading-timestamp-sec | 开头拼秒级时间戳 | support-web、summary-legal |
| F2 | leading-user-session | 开头拼用户名/会话编号 | support-app、support-escal |
| F3 | leading-trace-tag | 开头拼 trace/随机标签 | coding-gen、coding-debug 等 |
| F4 | tool-order-shuffle | 工具列表顺序随机 | coding-review、coding-gen、coding-test |
| F5 | history-jitter | 历史/背景**从前面随机截断**，破坏前缀 | coding-debug、summary-news |
| F6 | leading-timestamp-min | 开头拼分钟级时间戳 | support-voice |
| F7 | leading-space-jitter | 开头空白/缩进抖动 | support-voice |
| F8 | leading-debug-float | 开头 debug 随机浮点字段 | coding-test、summary-med |
| F9 | volatile-at-tail | 动态内容放尾部（**正确写法对照组**） | support-clean、coding-clean、summary-batch |
| F10 | banner-rotate | 开头轮播 banner | summary-legal |

14 个调用方分布在客服(5)、写代码助手(5)、批量摘要(4) 三条业务线；
其中 3 个 F9 对照组应当被诊断为“无缺陷、保持现状”。

## 仿真模型

- **分词**：在生成语料上训练确定性 BPE，按子词 token 切块；缓存块大小默认 16 token。
- **缓存**：每 GPU 一棵前缀树，只缓存“前缀块”；请求尾部不变成缓存；
  容量按块计，LRU 淘汰一个块时连带回收其子树。
- **TTFT(ms)** = 排队等待 + 命中块读取(`cache_hit_ms_per_block`) +
  未命中 token 的 prefill(`prefill_ms_per_token`)。每 GPU prefill 并发槽有限，
  高峰请求超过槽位即排队，因此命中率下降会通过 prefill 量放大 TTFT。
- **路由**：随机（现状，前缀被打散到多台）/ 轮询 / 按调用方 / 前缀亲和。

## 损失归因的两种度量口径

- **头部/工具类缺陷（F1-F4,F6-F8,F10）**：在隔离的超大单缓存上度量——它们的损失是
  “共享前缀根本建不起来”，加多少显存都救不回来，无限缓存口径能干净地隔离单缺陷贡献。
- **历史截断 F5**：在**真实多 GPU 拓扑**下度量。单 GPU 容量够时每个截断变体最终都能存下
  （近乎全命中），F5 的真实损失是变体被打散到多台后、各自抢占有限容量造成的**碎片化**，
  只有在容量受限的多机环境才显现。

## 八个改法场景

| 场景 | 改动 |
|---|---|
| S0 | 现状：随机路由 + 原缓存 |
| S1 | **只加显存**（缓存×4），不改代码不调路由（关键对照） |
| S2 | 会变内容挪到稳定前缀之后 |
| S3 | 工具列表固定顺序 |
| S4 | 历史/背景截断方式固定（恢复统一的规范头） |
| S5 | 前缀亲和路由，同前缀固定到同一台 |
| S6 | 全部调用方代码改造（S2+S3+S4） |
| S7 | 组合拳：代码改造 + 前缀路由 + 缓存×4 |

所有场景用**同一份请求日志、同一套到达时间和硬件时序**，只有一个变量不同，结果可直接比较。

## 看板四个视图

1. **总览/改法对比**：KPI、8 场景命中率与 TTFT 柱状图、损失归因条形图、每 GPU 缓存负载；
2. **调用方命中率/损失归因**：埋点 vs 检出逐行对照（验收点），点行展开改写建议；
3. **提示词分段复用**：每条提示词按 token 画成可复用（绿）/易变（红）/当前输入（黄）色块；
4. **命中率时间曲线**：30 分钟分桶，含早晚高峰、TTFT 曲线、分调用方曲线。

## 接真实日志

把网关日志转成每行一个 JSON、含 `caller_id`、`ts`、`messages` 的 JSONL，
在 `requests.jsonl` 同目录放一个在该语料上训练的 `tokenizer.json`（或复用随产物生成的），
即可跳过生成阶段直接跑：

```bash
python3 -m prefix_cache_sim.cli run --data-dir <dir> --reuse-log
```
