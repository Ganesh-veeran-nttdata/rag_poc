"""Build an optional copy of a chosen Streamlit entry file. Never edit an original."""
import argparse
import ast
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
UI = HERE.parents[1] / "03_rag_llm_integration"
OLD = "rerank_word_sops_persistent"


def make_copy(src, folder):
    path = Path(src)
    if (path.name != src or path.suffix != ".py" or path.stem.endswith("_v4")
            or not path.stem.isidentifier()):
        raise ValueError("Pass an original .py filename only")
    original = (folder / src).resolve()
    if original.parent != folder.resolve():
        raise ValueError("Choose a local entry point directly inside the UI folder")
    raw = original.read_bytes()
    tree = ast.parse(raw, filename=src)
    modules = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    if not any(m == "streamlit" or m.startswith("streamlit.") for m in modules):
        raise ValueError("Selected file is not a recognized Streamlit entry point")
    imports = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
               and n.module == OLD and n.level == 0]
    if len(imports) != 1 or any(a.name not in {"get_retriever", "retrieve_sop"}
                               for a in imports[0].names):
        raise ValueError("No unique supported direct retrieval import. No changes made.")
    lines = raw.splitlines(keepends=True)
    i = imports[0].lineno - 1
    pattern = rb"^(\s*from\s+)rerank_word_sops_persistent(?=\s+import\b)"
    lines[i], count = re.subn(pattern, rb"\1sop_v4", lines[i])
    if count != 1:
        raise ValueError("Unrecognized import formatting. No changes made.")
    updated = b"".join(lines)
    compile(updated, str(original), "exec")
    output = original.with_name(original.stem + "_v4.py")
    with output.open("xb") as dest:
        dest.write(updated)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filename", nargs="?")
    args = parser.parse_args()
    if not args.filename:
        print("Streamlit files importing the original retriever (check which one has the LLM):")
        for path in sorted(UI.glob("*.py")):
            text = path.read_text(encoding="utf-8-sig", errors="replace")
            if "streamlit" in text and OLD in text:
                print(path.name)
        return
    try:
        out = make_copy(args.filename, UI)
    except (ValueError, SyntaxError, OSError) as exc:
        sys.exit(f"Stopped: {exc}")
    print("Created a separate UI copy. Original unchanged. Run from project root:")
    print(fr'& ".\.venv\Scripts\python.exe" -m streamlit run ".\03_rag_llm_integration\{out.name}" --server.address 127.0.0.1 --server.port 8503 --browser.gatherUsageStats false')


if __name__ == "__main__":
    main()
