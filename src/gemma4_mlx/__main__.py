"""终端多轮对话入口。"""

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="在终端与本地 Gemma 4 模型对话。")
    parser.add_argument("checkpoint", nargs="?", default="gemma-4-E2B-it", help="本地模型路径")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="每轮最多生成的 token 数")
    parser.add_argument("--greedy", action="store_true", help="每步选择概率最高的 token")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens 必须大于零")

    from . import GemmaModel

    print(f"正在加载 {args.checkpoint}…", flush=True)
    model = GemmaModel.from_pretrained(args.checkpoint)
    history = []
    print("输入 /reset 清空对话，输入 /exit 或按 Ctrl+D 退出。")

    try:
        while True:
            text = input("你 > ").strip()
            if text == "/exit":
                return 0
            if text == "/reset":
                history.clear()
                print("已清空对话。")
                continue
            if not text:
                continue

            history.append({"role": "user", "content": text})
            print("Gemma > ", end="", flush=True)
            reply = []
            for chunk in model.stream_chat(
                history, temperature=0 if args.greedy else None, max_new_tokens=args.max_new_tokens
            ):
                print(chunk, end="", flush=True)
                reply.append(chunk)
            print()
            history.append({"role": "assistant", "content": "".join(reply)})
    except EOFError:
        print()
        return 0
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
