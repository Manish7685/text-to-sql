"""Pull the SQL out of a model completion and judge its format (design §4, §5)."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

# ```sql ... ``` (the language tag is required by the prompt; matching is case-insensitive).
_BLOCK = re.compile(r"```[ \t]*sql[ \t]*\n(.*?)```", re.IGNORECASE | re.DOTALL)


class Extracted(BaseModel):
    model_config = ConfigDict(frozen=True)

    sql: str | None
    format_ok: bool
    n_blocks: int


def extract_sql(completion: str) -> Extracted:
    """``format_ok`` means exactly one ```sql block and nothing but whitespace outside it."""
    blocks = _BLOCK.findall(completion)
    if not blocks:
        return Extracted(sql=None, format_ok=False, n_blocks=0)
    sql = blocks[0].strip().rstrip(";").strip() or None
    outside = _BLOCK.sub("", completion).strip()
    return Extracted(sql=sql, format_ok=len(blocks) == 1 and not outside, n_blocks=len(blocks))
