from __future__ import annotations

def export_summary(text: str, path: str) -> None:
	with open(path, "w", encoding="utf-8") as f:
		f.write(text)
