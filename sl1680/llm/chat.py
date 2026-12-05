#!/home/debian/nfs/llm/.venv/bin/python
import sys
import time
from llama_cpp import Llama

MODEL_PATH = "/home/debian/nfs/llm/models/qwen2.5-0.5b-instruct-q4_0.gguf"

def main():
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_threads=4,
        verbose=False,
    )

    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
        t0 = time.time()
        out = llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.7,
        )
        dt = time.time() - t0
        reply = out["choices"][0]["message"]["content"].strip()
        toks = out["usage"]["completion_tokens"]
        print(reply)
        print(f"\n[{toks} tokens, {dt:.2f}s, {toks/dt:.2f} tok/s]", file=sys.stderr)
        return

    print("Qwen2.5-0.5B-Instruct (sl1680) - 'exit' 또는 Ctrl+C로 종료")
    history = []
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user_input})
        print("AI> ", end="", flush=True)
        t0 = time.time()
        full_reply = []
        for chunk in llm.create_chat_completion(
            messages=history[-6:],
            max_tokens=256,
            temperature=0.7,
            stream=True,
        ):
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                print(delta, end="", flush=True)
                full_reply.append(delta)
        dt = time.time() - t0
        print(f"\n({dt:.2f}s)")
        history.append({"role": "assistant", "content": "".join(full_reply)})

if __name__ == "__main__":
    main()
