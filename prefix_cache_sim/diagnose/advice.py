"""Per-caller rewrite advice: which lines to change, how many hit points come
back. Combines wire-level detection with counterfactual recovery numbers."""
from __future__ import annotations

from typing import Dict, List

FLAW_ADVICE = {
    "F1": {
        "title": "删除/后移秒级时间戳",
        "where": "组装 system 消息的第一行（[time YYYY-MM-DD HH:MM:SS]）",
        "fix": "把时间戳从 system 前缀移到最后一条 user 消息末尾，或改为日志字段，"
               "不要参与 prompt 拼接；秒级时间每秒都让整条前缀失效。",
    },
    "F2": {
        "title": "用户名/会话编号后移",
        "where": "system 消息开头的 [user ... session ...] 行",
        "fix": "身份信息放到请求尾部的 user 上下文块；system 模板保持全调用方共享。",
    },
    "F3": {
        "title": "trace/随机标签移出 prompt 前缀",
        "where": "system 消息开头的 [trace ...] 行",
        "fix": "traceId 放在 HTTP header 或日志上下文；如必须入 prompt，放到最后。",
    },
    "F4": {
        "title": "工具列表固定顺序",
        "where": "生成 'Available tools:' 列表的循环（当前对 dict/set 直接遍历或 shuffle）",
        "fix": "按工具名排序后再编号输出；工具定义文本保持不变，只固定顺序，"
               "这样工具块整体成为可复用前缀。",
    },
    "F5": {
        "title": "固定历史消息截断规则",
        "where": "构造多轮历史/背景材料时的随机截断（random.randint 取 keep 条数处）",
        "fix": "改为确定性规则，例如始终保留最近 6 条、超长时从最旧的整条丢弃；"
               "不要按 token 数随机切，保证同一轮历史在所有请求里字节一致。",
    },
    "F6": {
        "title": "分钟级时间戳后移",
        "where": "system 消息开头的 [time ... HH:MM] 行",
        "fix": "同 F1：时间类字段一律后移到 user 尾部或移出 prompt。",
    },
    "F7": {
        "title": "去掉开头缩进抖动",
        "where": "prompt 模板最前面的随机空格/缩进",
        "fix": "模板首字符固定；格式化时不要在 system 内容前补不定长空白。",
    },
    "F8": {
        "title": "删除开头 debug 浮点字段",
        "where": "system 消息开头的 [debug sampling_rate=... shard=...] 行",
        "fix": "采样率等调试指标走监控系统；随机浮点让每个请求的前缀都不同，"
               "必须从 prompt 头部移除（尾部也不建议，直接删除）。",
    },
    "F10": {
        "title": "轮播 banner 后移或固定",
        "where": "system 消息开头的 [SYSTEM NOTICE]/[SERVICE UPDATE] 轮播句",
        "fix": "公告内容放到稳定 system 之后，或改为低频更新的固定文案；"
               "轮播一次就把该调用方全部前缀打散一次。",
    },
    "F9": {
        "title": "保持现状（动态内容已在尾部）",
        "where": "—",
        "fix": "该调用方把 user/job/trace/时间放在请求尾部，前缀稳定，是推荐写法，"
               "无需改造。",
    },
}


def build_advice(detections: List[dict], ground: dict,
                 caller_flaw_recovery: Dict[str, Dict[str, int]],
                 baseline_by_caller: Dict[str, dict],
                 combined_by_caller: Dict[str, dict] = None) -> List[dict]:
    """Per-caller rewrite advice.

    Individual flaw gains are counterfactuals measured one defect at a time;
    when a caller has several head defects they overlap (each alone breaks the
    same shared prefix), so they must NOT be summed. The honest total is the
    hit rate from the all-fixes run (`combined_by_caller`, scenario S6), which
    is passed in and used directly instead of adding per-flaw numbers.
    """
    combined_by_caller = combined_by_caller or {}
    gt = {c["caller_id"]: c for c in ground["callers"]}
    out = []
    for det in detections:
        cid = det["caller_id"]
        spec = gt.get(cid, {})
        base = baseline_by_caller.get(cid, {})
        total_tokens = base.get("total_prompt_tokens", 0)
        items = []
        for f in det["flaws"]:
            flaw_id = f["flaw_id"]
            recovered = caller_flaw_recovery.get(cid, {}).get(flaw_id, 0)
            gain_pp = round(100 * recovered / total_tokens, 2) if total_tokens else 0
            advice = FLAW_ADVICE.get(flaw_id, {"title": flaw_id, "where": "",
                                               "fix": ""})
            items.append({
                "flaw_id": flaw_id,
                "title": advice["title"],
                "where_to_change": advice["where"],
                "how_to_fix": advice["fix"],
                "detected": f,
                "recoverable_tokens": recovered,
                "hit_rate_gain_pp": gain_pp,
            })
        items.sort(key=lambda x: -x["recoverable_tokens"])

        if det["tail_dynamic_correct"] and not items:
            items.append({
                "flaw_id": "F9",
                "title": FLAW_ADVICE["F9"]["title"],
                "where_to_change": "—",
                "how_to_fix": FLAW_ADVICE["F9"]["fix"],
                "detected": {"flaw_id": "F9"},
                "recoverable_tokens": 0,
                "hit_rate_gain_pp": 0.0,
            })

        base_rate = base.get("token_hit_rate", 0)
        combined_rate = combined_by_caller.get(cid, {}).get(
            "token_hit_rate", base_rate)
        # real, non-overlapping total from the all-fixes simulation
        total_gain = max(0.0, (combined_rate - base_rate) * 100)
        overlap = len(items) > 1 and total_gain < sum(
            i["hit_rate_gain_pp"] for i in items) - 1e-9
        out.append({
            "caller_id": cid,
            "name": spec.get("name", cid),
            "line": spec.get("line", ""),
            "baseline_hit_rate": base_rate,
            "baseline_ttft_p95_ms": base.get("ttft_p95_ms", 0),
            "planted_flaws": spec.get("flaws", []),
            "detected_flaw_ids": [f["flaw_id"] for f in det["flaws"]],
            "advice": items,
            "per_flaw_gains_overlap": overlap,
            "total_hit_rate_gain_pp": round(total_gain, 2),
            "expected_hit_rate_after": round(combined_rate, 4),
        })
    return out
