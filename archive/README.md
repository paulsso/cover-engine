# Archived: Claude art director

`director.py` was the LLM art director (Claude reads the listening and form sheets, proposes
contrasting scores, picks one from a contact sheet and refines it against its renders).
It has been replaced in the pipeline by the rule-based `cover_engine/compose.py`.

To bring it back: move it into `cover_engine/`, `pip install anthropic`, set `ANTHROPIC_API_KEY`
(or `ant auth login`), and re-add a CLI command that calls `direct(...)`. Its imports of
`render`, `analyze` and `sheet` still match the package; `contact_sheet` now lives in `sheet.py`.
