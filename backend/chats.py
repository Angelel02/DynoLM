"""Persistent conversation storage (chats.json) for DynoLM."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.config import PROJECT_ROOT

CHATS_PATH: Path = PROJECT_ROOT / "chats.json"


class ChatRecord(BaseModel):
    """Saved chat conversation with per-chat memory and model preference."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New Chat"
    memory_enabled: bool = True
    selected_model: str = "auto"
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ChatStore:
    """Thread-safe atomic JSON store for saved chat conversations."""

    def __init__(self, chats_path: Optional[Path] = None) -> None:
        self.chats_path = Path(chats_path) if chats_path else CHATS_PATH
        self._lock = threading.RLock()

    def _read_all(self) -> Dict[str, Dict[str, Any]]:
        if not self.chats_path.exists():
            return {}
        try:
            raw = json.loads(self.chats_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
        return {}

    def _write_all(self, data: Dict[str, Dict[str, Any]]) -> None:
        self.chats_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.chats_path.with_name(f"{self.chats_path.name}.tmp.{os.getpid()}")
        serialized = json.dumps(data, indent=2, ensure_ascii=False)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, self.chats_path)

    def list_chats(self) -> List[Dict[str, Any]]:
        """Return chat summaries sorted by most recently updated first."""
        with self._lock:
            all_chats = self._read_all()
            summaries: List[Dict[str, Any]] = []
            for cid, item in all_chats.items():
                msgs = item.get("messages") or []
                last_text = ""
                if msgs:
                    last_text = str(msgs[-1].get("content") or "")[:90]
                summaries.append(
                    {
                        "id": cid,
                        "title": item.get("title") or "New Chat",
                        "memory_enabled": bool(item.get("memory_enabled", True)),
                        "selected_model": item.get("selected_model") or "auto",
                        "message_count": len(msgs),
                        "preview": last_text,
                        "created_at": item.get("created_at") or "",
                        "updated_at": item.get("updated_at") or "",
                    }
                )
            summaries.sort(key=lambda c: c.get("updated_at") or "", reverse=True)
            return summaries

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            all_chats = self._read_all()
            item = all_chats.get(chat_id)
            return dict(item) if item else None

    def create_chat(
        self,
        title: str = "New Chat",
        memory_enabled: bool = True,
        selected_model: str = "auto",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            record = ChatRecord(
                title=title.strip() or "New Chat",
                memory_enabled=memory_enabled,
                selected_model=selected_model or "auto",
                messages=messages or [],
            )
            all_chats = self._read_all()
            payload = record.model_dump(mode="json")
            all_chats[record.id] = payload
            self._write_all(all_chats)
            return payload

    def update_chat(self, chat_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            all_chats = self._read_all()
            existing = all_chats.get(chat_id)
            if not existing:
                # Upsert cleanly if not present
                existing = ChatRecord(id=chat_id).model_dump(mode="json")

            if "title" in patch and isinstance(patch["title"], str):
                existing["title"] = patch["title"].strip() or "New Chat"
            if "memory_enabled" in patch:
                existing["memory_enabled"] = bool(patch["memory_enabled"])
            if "selected_model" in patch and isinstance(patch["selected_model"], str):
                existing["selected_model"] = patch["selected_model"].strip() or "auto"
            if "messages" in patch and isinstance(patch["messages"], list):
                existing["messages"] = patch["messages"]

            existing["updated_at"] = datetime.now(timezone.utc).isoformat()
            validated = ChatRecord.model_validate(existing).model_dump(mode="json")
            all_chats[chat_id] = validated
            self._write_all(all_chats)
            return validated

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            all_chats = self._read_all()
            if chat_id not in all_chats:
                return False
            del all_chats[chat_id]
            self._write_all(all_chats)
            return True


chat_store = ChatStore()
