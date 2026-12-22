import base64
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from onyx.configs.constants import DocumentSource
from onyx.db.models import Document, User
from onyx.db.postgres_tool_models import DocumentCursor, DocumentOrder
from onyx.tools.models import ToolCallException
from onyx.tools.tool_implementations.postgres import postgres_tool


def test_rows_the_recheck_drops_are_not_listed() -> None:
    """The postgres tool lists document titles and links: the personal index
    re-check (EE) runs on the page before it is shown."""
    user = User(id=uuid4(), email="alice@co.com")
    rows = [
        (Document(id="kept"), DocumentSource.GOOGLE_DRIVE),
        (Document(id="revoked"), DocumentSource.GOOGLE_DRIVE),
    ]
    calls: list[list[str]] = []

    tool_session = MagicMock()

    def recheck(
        checked_user: User,
        document_ids: list[str],
        notices: None,
        *,
        db_session: Session,
    ) -> set[str]:
        assert checked_user is user
        assert notices is None
        # One pooled connection: the selection runs on the tool's session.
        assert db_session is tool_session
        calls.append(document_ids)
        return {"kept"}

    with patch.object(
        postgres_tool, "fetch_ee_implementation_or_noop", return_value=recheck
    ):
        kept = postgres_tool._rechecked_rows(tool_session, user, rows)
        assert postgres_tool._rechecked_rows(tool_session, user, []) == []

    assert [doc.id for doc, _ in kept] == ["kept"]
    assert calls == [["kept", "revoked"]]


def test_without_ee_every_row_is_listed() -> None:
    rows = [(Document(id="a"), DocumentSource.GOOGLE_DRIVE)]

    assert (
        postgres_tool._rechecked_rows(
            MagicMock(), User(id=uuid4(), email="a@co.com"), rows
        )
        == rows
    )


def test_a_page_the_recheck_empties_keeps_its_cursor() -> None:
    """Every row of a page can drop while more documents match: the answer
    gives the cursor and does not say the listing ended."""
    text = postgres_tool._format_document_page(
        [],
        total=None,
        continued=True,
        next_cursor="abc",
        order=DocumentOrder.UPDATED_DESC,
    )

    assert "next_cursor: abc" in text
    assert "No more matching documents" not in text


class _DictCache:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}

    def set(self, key: str, value: str, ex: int) -> None:  # noqa: ARG002
        self.values[key] = value.encode()

    def get(self, key: str) -> bytes | None:
        return self.values.get(key)


def test_a_cursor_on_a_dropped_row_stays_on_the_server() -> None:
    """The cursor names the last row: its title (title orders) and its id.
    When the re-check dropped that row, the model gets a random key."""
    cache = _DictCache()
    token = postgres_tool._encode_cursor(
        DocumentCursor(sort_value="Secret plan", document_id="revoked"), "query-a"
    )
    shown = [(Document(id="kept"), DocumentSource.GOOGLE_DRIVE)]

    with patch.object(postgres_tool, "get_cache_backend", return_value=cache):
        for_model = postgres_tool._cursor_for_model(
            token, postgres_tool._cursor_row_shown("revoked", shown)
        )
        assert for_model.startswith("s.")
        assert "Secret" not in base64.urlsafe_b64decode(
            for_model[2:] + "=" * (-len(for_model[2:]) % 4)
        ).decode(errors="ignore")
        assert postgres_tool._cursor_from_model(for_model) == token

        assert (
            postgres_tool._cursor_for_model(
                token, postgres_tool._cursor_row_shown("kept", shown)
            )
            == token
        )
        with pytest.raises(ToolCallException):
            postgres_tool._cursor_from_model("s.unknown")
