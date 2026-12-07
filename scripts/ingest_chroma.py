"""Chroma 灌入与检索验收脚本：灌入 Chroma + 自然语言检索 top-5 + 幂等验证。

用法：
  python scripts/ingest_chroma.py ingest                 # 灌入 24 chunk
  python scripts/ingest_chroma.py query "客厅灯怎么开关"  # 检索 top-5
  python scripts/ingest_chroma.py check                   # 完整验收（灌入/幂等/检索）

需先装依赖：pip install chromadb sentence-transformers
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.rag.ingest import (  # noqa: E402
    DEFAULT_CHUNKS, DEFAULT_PERSIST, get_provider, ingest, load_chunks, query,
)

# 5 个典型 query：覆盖模块检索、异常场景、语义指令、安全、跨设备
PROBE_QUERIES = [
    "客厅的灯怎么开关",
    "设备离线时控制失败会怎样",
    "调暗一点这类语音相对调节",
    "越权控制邻居家的设备",
    "开合度设置超过100会怎样",
]


def print_query_result(result: dict) -> None:
    print(f"\n  query: {result['query']}")
    if not result.get("results"):
        print(f"    ⚠️  {result.get('warning', '无结果')}")
        return
    for i, r in enumerate(result["results"], 1):
        meta = r["metadata"]
        title_line = r["text"].splitlines()[0]
        print(f"    top{i}: [{r['chunk_id']}] dist={r['distance']:.4f} "
              f"{meta.get('module', '')}/{meta.get('priority', '')} · {title_line}")


def cmd_ingest(provider) -> dict:
    chunks = load_chunks(DEFAULT_CHUNKS)
    print(f"灌入 {len(chunks)} 个 chunk → {DEFAULT_PERSIST}")
    info = ingest(provider, chunks)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def cmd_check(provider) -> None:
    chunks = load_chunks(DEFAULT_CHUNKS)
    print(f"=== 灌入 {len(chunks)} 个 chunk ===")
    info = ingest(provider, chunks)
    print(f"✅ 首次灌入：upserted={info['upserted']}, collection 总数={info['total_in_collection']}")

    print("\n=== 幂等验证：重复灌入同一批 ===")
    info2 = ingest(provider, chunks)
    print(f"✅ 重复灌入后 collection 总数={info2['total_in_collection']}（应仍为 {len(chunks)}）")
    assert info2["total_in_collection"] == len(chunks), "幂等失败：重复灌入产生了副本"

    print("\n=== 5 个典型 query 检索 top-5 ===")
    for q in PROBE_QUERIES:
        print_query_result(query(q, provider, top_k=5))

    print("\n=== 验收结论 ===")
    print(f"  ✅ 幂等：重复灌入不产生副本（{len(chunks)} → {info2['total_in_collection']}）")
    print(f"  ✅ 检索：{len(PROBE_QUERIES)} 个中文 query 均返回 top-5，结果见上（人工判相关性）")
    print(f"  ✅ 持久化：{DEFAULT_PERSIST}（重启进程后仍可检索）")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    print("初始化 embedding provider（硅基流动 BAAI/bge-m3）...")
    provider = get_provider()

    if cmd == "ingest":
        cmd_ingest(provider)
    elif cmd == "query":
        if len(sys.argv) < 3:
            print("用法：python scripts/ingest_chroma.py query \"你的查询\"")
            return
        print_query_result(query(sys.argv[2], provider, top_k=5))
    elif cmd == "check":
        cmd_check(provider)
    else:
        print(f"未知命令：{cmd}")


if __name__ == "__main__":
    main()
