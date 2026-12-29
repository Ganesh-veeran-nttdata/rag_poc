# SOP v4 | Focused definitions for the Word SOP POC

This module wraps the existing persistent retriever. It needs the project environment, active index, model and scripts from your Windows project. No pip install, model download or re-ingestion is required. The original engine still performs its normal cache checks. This module does not publish a new index, modify the thresholds, or call the LLM.

## Installation and VM check

Place SOP_Retrieval_v4.zip in F:\RAG POC through your approved transfer process. Run the following in PowerShell. Use a fresh destination so a previous variant is not overwritten.

```powershell
Set-Location "F:\RAG POC"
if (Test-Path ".\02_embedding_and_ingestion\sop_v4") { throw "sop_v4 already exists. Check it before extracting." }
Expand-Archive -LiteralPath ".\SOP_Retrieval_v4.zip" -DestinationPath ".\02_embedding_and_ingestion" -ErrorAction Stop
& ".\.venv\Scripts\python.exe" ".\02_embedding_and_ingestion\sop_v4\check.py"
```

The check compares the original and new paths on 13 questions for the three current SOPs. Old/new are the ranks of the first matching passage. A dash means the expected check failed. REVIEW is expected on the four unrelated prompts. Q09 through Q12 check that one short matching definition appears first. They check both the exact label and expected wording. A new failure or a drop in rank requires review. The tests check retrieval, not LLM output. The first eight cases follow the earlier examples and are not a replacement for your original suite. Expected strings and document names are confined to the test code.

If Q10 fails, note the label count, eligible count, decision and old/new result. Zero matches may indicate another index, missing separators, a split label or a different label format. Zero eligible matches can mean missing or flagged metadata. Do not turn off validation to force a match. If Q10 passes and the integrated UI still fails, confirm the running UI uses this engine and check its own evidence filtering before changing any prompts. Keep sensitive source text and terminal screenshots on the VM.

## Standalone terminal use

```powershell
& ".\.venv\Scripts\python.exe" ".\02_embedding_and_ingestion\sop_v4\check.py" --interactive
```

Enter a question. Type exit to stop. Uses local evidence only. No Uvicorn or Streamlit server is required.

## Integration after passing the checks

In a process where 02_embedding_and_ingestion is already on sys.path:

```python
from sop_v4 import retrieve
result = retrieve("Who assigns the Alternate ID?", top_k=3)
if result["status"] == "CANDIDATES_FOUND":
    for item in result["evidence"]:
        print(item["source"], item["section"], item["text"])
```

get_retriever() and retrieve_sop() are exported too. Call get_retriever().retrieve(question, top_k=3) for the same dictionary format. top_k is a maximum. A focused lookup can return one exact line. Never merge review_evidence into approved answer context. The V4 module itself does not claim that unflagged passages have been manually validated.

## Optional Streamlit preview

The actual filename of your LLM-integrated UI is unconfirmed. List possible files with:

```powershell
& ".\.venv\Scripts\python.exe" ".\02_embedding_and_ingestion\sop_v4\preview.py"
```

For a compatible entry script, run the same command with the actual integrated filename appended in quotes. Example for a retrieval-only UI:

```powershell
& ".\.venv\Scripts\python.exe" ".\02_embedding_and_ingestion\sop_v4\preview.py" "rag_test_ui_optimized.py"
```

The helper accepts an existing Streamlit file inside 03_rag_llm_integration with one supported direct 'from rerank_word_sops_persistent import get_retriever' or 'retrieve_sop' import. It writes a new _v4.py copy and prints the command to run it on localhost port 8503. It refuses to overwrite an existing copy. If the application uses an API or another intermediate module this helper will not change that wiring. The original UI and API remain unchanged. Never start rag_api.py with Streamlit.

Verify the new UI by comparing the two ID questions and an unrelated question. Check the exact evidence and the generated answer separately. If the UI passes an additional score threshold, a recovered definition could still be excluded. Verify this before handover. To roll back, stop the preview and use the original command.

## Design limits

* Automatically builds a separate label lookup from the active retriever's searchable paragraph records at startup. No query text, client name, chunk IDs, or answers are hardcoded in the engine.
* Targets short English field definitions such as 'Field: ... assigned by ...'. Understands a limited set of question forms, including 'Who assigns ...?', 'Who is ... assigned by?', 'Define ...' and 'What does ... stand for?'. Normalizes casing, whitespace and identification number/ID. It does not infer arbitrary aliases or parse chart arrows. Only explicit requires_validation=False paragraph records with sources are eligible. Unrecognized question forms, OCR, table and general retrieval use the original path. This cannot fix every false positive or missed result in the original engine.
* A short direct quote is copied from the source. The chunk ID, document positions and numeric diagnostics refer to the parent chunk. The scores are not probabilities. The TF-IDF diagnostic is recomputed locally with the POC settings on first exact hit and may differ from the old pipeline. Exact hits are selected by label and evidence rules, not by those numbers. Numeric weights are for display compatibility. Do not infer which old filter rejected a match from these diagnostics alone.
* Conflicting eligible definitions, ambiguous short assignment labels and some conditional statements result in REVIEW. Automated checks cannot guarantee the intended sense of a word or completeness of a definition. Review exceptions, eligibility rules, cross-document collisions, OCR and table behavior independently. Use a permission-scoped collection for each account. The wrapper assumes the entire engine.records set is authorized for the caller. It does not implement user access control.
* Local synthetic tests can be run via .venv\Scripts\python.exe .\02_embedding_and_ingestion\sop_v4\test_local.py. They use a stand-in for the old retriever. Use the real VM checks before rollout. Restart the test process if the active index changes.
