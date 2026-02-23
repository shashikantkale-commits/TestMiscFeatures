"""Session Manager module for ANDES chatbot.

Provides session management with JSON persistence, context save/load functionality,
session history management, and pronoun resolution support.
"""

import json
import os
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class EntityReference:
    """Represents an entity mentioned in conversation for pronoun resolution."""

    entity_id: str
    name: str
    entity_type: str  # 'person', 'object', 'concept', 'location', 'organization'
    aliases: list[str] = field(default_factory=list)
    last_mentioned_turn: int = 0
    mention_count: int = 1
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert entity reference to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EntityReference":
        """Create entity reference from dictionary."""
        return cls(**data)


@dataclass
class ConversationTurn:
    """Represents a single turn in the conversation."""

    turn_id: int
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: str
    entities_mentioned: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert conversation turn to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConversationTurn":
        """Create conversation turn from dictionary."""
        return cls(**data)


@dataclass
class Session:
    """Represents a chatbot session with conversation history and entity tracking."""

    session_id: str
    created_at: str
    updated_at: str
    conversation_history: list[ConversationTurn] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    entities: dict[str, EntityReference] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert session to dictionary for JSON serialization."""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "conversation_history": [turn.to_dict() for turn in self.conversation_history],
            "context": self.context,
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Session":
        """Create session from dictionary."""
        return cls(
            session_id=data["session_id"],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            conversation_history=[
                ConversationTurn.from_dict(turn) for turn in data.get("conversation_history", [])
            ],
            context=data.get("context", {}),
            entities={
                k: EntityReference.from_dict(v) for k, v in data.get("entities", {}).items()
            },
            metadata=data.get("metadata", {}),
        )


class SessionManager:
    """Manages chatbot sessions with persistence, context, and pronoun resolution."""

    PRONOUN_MAP = {
        "it": ["object", "concept"],
        "they": ["person", "organization"],
        "them": ["person", "organization"],
        "he": ["person"],
        "him": ["person"],
        "she": ["person"],
        "her": ["person"],
        "that": ["object", "concept", "location"],
        "this": ["object", "concept", "location"],
        "there": ["location"],
        "those": ["object", "concept"],
        "these": ["object", "concept"],
    }

    def __init__(self, base_dir: Optional[str] = None):
        """Initialize session manager with storage directory.

        Args:
            base_dir: Base directory for session storage.
                     Defaults to ~/.andes_chatbot/sessions/
        """
        if base_dir is None:
            home_dir = Path.home()
            self.base_dir = home_dir / ".andes_chatbot" / "sessions"
        else:
            self.base_dir = Path(base_dir)

        self._ensure_directory_exists()
        self._active_sessions: dict[str, Session] = {}

    def _ensure_directory_exists(self) -> None:
        """Create the sessions directory if it doesn't exist."""
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _get_session_path(self, session_id: str) -> Path:
        """Get the file path for a session."""
        return self.base_dir / f"{session_id}.json"

    def _generate_session_id(self) -> str:
        """Generate a unique session identifier."""
        return str(uuid.uuid4())

    def _get_current_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        return datetime.utcnow().isoformat() + "Z"

    def create_session(self, session_id: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> Session:
        """Create a new session.

        Args:
            session_id: Optional custom session ID. If not provided, a UUID is generated.
            metadata: Optional metadata to associate with the session.

        Returns:
            The newly created Session object.
        """
        if session_id is None:
            session_id = self._generate_session_id()

        timestamp = self._get_current_timestamp()
        session = Session(
            session_id=session_id,
            created_at=timestamp,
            updated_at=timestamp,
            metadata=metadata or {},
        )

        self._active_sessions[session_id] = session
        self.save_session(session)
        return session

    def save_session(self, session: Session) -> None:
        """Save session to persistent storage.

        Args:
            session: The session to save.
        """
        session.updated_at = self._get_current_timestamp()
        session_path = self._get_session_path(session.session_id)

        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(session.to_dict(), f, indent=2, ensure_ascii=False)

        self._active_sessions[session.session_id] = session

    def load_session(self, session_id: str) -> Optional[Session]:
        """Load a session from persistent storage.

        Args:
            session_id: The ID of the session to load.

        Returns:
            The loaded Session object, or None if not found.
        """
        if session_id in self._active_sessions:
            return self._active_sessions[session_id]

        session_path = self._get_session_path(session_id)
        if not session_path.exists():
            return None

        with open(session_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        session = Session.from_dict(data)
        self._active_sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """Retrieve a session by ID.

        Args:
            session_id: The ID of the session to retrieve.

        Returns:
            The Session object, or None if not found.
        """
        return self.load_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session from storage.

        Args:
            session_id: The ID of the session to delete.

        Returns:
            True if the session was deleted, False if not found.
        """
        session_path = self._get_session_path(session_id)
        if session_path.exists():
            session_path.unlink()
            self._active_sessions.pop(session_id, None)
            return True
        return False

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all available sessions.

        Returns:
            A list of session summaries containing id, created_at, updated_at,
            and conversation turn count.
        """
        sessions = []
        for session_file in self.base_dir.glob("*.json"):
            try:
                with open(session_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                sessions.append({
                    "session_id": data.get("session_id"),
                    "created_at": data.get("created_at"),
                    "updated_at": data.get("updated_at"),
                    "turn_count": len(data.get("conversation_history", [])),
                    "metadata": data.get("metadata", {}),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return sorted(sessions, key=lambda x: x.get("updated_at", ""), reverse=True)

    def save_context(self, session_id: str, context: dict[str, Any]) -> bool:
        """Save conversation context for a session.

        Args:
            session_id: The ID of the session.
            context: The context data to save.

        Returns:
            True if successful, False if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return False

        session.context.update(context)
        self.save_session(session)
        return True

    def load_context(self, session_id: str) -> Optional[dict[str, Any]]:
        """Load conversation context for a session.

        Args:
            session_id: The ID of the session.

        Returns:
            The context dictionary, or None if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None
        return session.context

    def add_conversation_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        entities_mentioned: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Optional[ConversationTurn]:
        """Add a conversation turn to the session history.

        Args:
            session_id: The ID of the session.
            role: The role of the speaker ('user' or 'assistant').
            content: The content of the message.
            entities_mentioned: Optional list of entity IDs mentioned in this turn.
            metadata: Optional metadata for the turn.

        Returns:
            The created ConversationTurn, or None if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None

        turn_id = len(session.conversation_history)
        turn = ConversationTurn(
            turn_id=turn_id,
            role=role,
            content=content,
            timestamp=self._get_current_timestamp(),
            entities_mentioned=entities_mentioned or [],
            metadata=metadata or {},
        )

        session.conversation_history.append(turn)

        for entity_id in turn.entities_mentioned:
            if entity_id in session.entities:
                session.entities[entity_id].last_mentioned_turn = turn_id
                session.entities[entity_id].mention_count += 1

        self.save_session(session)
        return turn

    def get_conversation_history(self, session_id: str, limit: Optional[int] = None) -> Optional[list[ConversationTurn]]:
        """Get conversation history for a session.

        Args:
            session_id: The ID of the session.
            limit: Optional maximum number of turns to return (most recent).

        Returns:
            List of ConversationTurn objects, or None if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None

        history = session.conversation_history
        if limit is not None:
            history = history[-limit:]
        return history

    def add_entity(
        self,
        session_id: str,
        name: str,
        entity_type: str,
        entity_id: Optional[str] = None,
        aliases: Optional[list[str]] = None,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Optional[EntityReference]:
        """Add an entity to the session for pronoun resolution tracking.

        Args:
            session_id: The ID of the session.
            name: The primary name of the entity.
            entity_type: Type of entity ('person', 'object', 'concept', 'location', 'organization').
            entity_id: Optional custom entity ID.
            aliases: Optional list of alternative names for the entity.
            attributes: Optional attributes dictionary for the entity.

        Returns:
            The created EntityReference, or None if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None

        if entity_id is None:
            entity_id = str(uuid.uuid4())

        current_turn = len(session.conversation_history)
        entity = EntityReference(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            aliases=aliases or [],
            last_mentioned_turn=current_turn,
            mention_count=1,
            attributes=attributes or {},
        )

        session.entities[entity_id] = entity
        self.save_session(session)
        return entity

    def update_entity(
        self,
        session_id: str,
        entity_id: str,
        name: Optional[str] = None,
        aliases: Optional[list[str]] = None,
        attributes: Optional[dict[str, Any]] = None,
    ) -> Optional[EntityReference]:
        """Update an existing entity's information.

        Args:
            session_id: The ID of the session.
            entity_id: The ID of the entity to update.
            name: Optional new name.
            aliases: Optional new aliases (replaces existing).
            attributes: Optional attributes to merge with existing.

        Returns:
            The updated EntityReference, or None if not found.
        """
        session = self.load_session(session_id)
        if session is None or entity_id not in session.entities:
            return None

        entity = session.entities[entity_id]
        if name is not None:
            entity.name = name
        if aliases is not None:
            entity.aliases = aliases
        if attributes is not None:
            entity.attributes.update(attributes)

        self.save_session(session)
        return entity

    def get_entity(self, session_id: str, entity_id: str) -> Optional[EntityReference]:
        """Get an entity by ID.

        Args:
            session_id: The ID of the session.
            entity_id: The ID of the entity.

        Returns:
            The EntityReference, or None if not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None
        return session.entities.get(entity_id)

    def get_entities_by_type(self, session_id: str, entity_type: str) -> list[EntityReference]:
        """Get all entities of a specific type.

        Args:
            session_id: The ID of the session.
            entity_type: The type of entities to retrieve.

        Returns:
            List of matching EntityReference objects.
        """
        session = self.load_session(session_id)
        if session is None:
            return []
        return [e for e in session.entities.values() if e.entity_type == entity_type]

    def resolve_pronoun(
        self,
        session_id: str,
        pronoun: str,
        context_turns: int = 5,
    ) -> Optional[EntityReference]:
        """Resolve a pronoun to the most likely entity reference.

        Uses recency and mention frequency to determine the most likely referent.

        Args:
            session_id: The ID of the session.
            pronoun: The pronoun to resolve (e.g., 'it', 'they', 'that').
            context_turns: Number of recent turns to consider for resolution.

        Returns:
            The most likely EntityReference, or None if no match found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None

        pronoun_lower = pronoun.lower()
        allowed_types = self.PRONOUN_MAP.get(pronoun_lower)
        if allowed_types is None:
            return None

        current_turn = len(session.conversation_history)
        min_turn = max(0, current_turn - context_turns)

        candidates = [
            entity for entity in session.entities.values()
            if entity.entity_type in allowed_types and entity.last_mentioned_turn >= min_turn
        ]

        if not candidates:
            return None

        return max(
            candidates,
            key=lambda e: (e.last_mentioned_turn, e.mention_count),
        )

    def get_pronoun_resolution_context(
        self,
        session_id: str,
        context_turns: int = 5,
    ) -> dict[str, Any]:
        """Get context information for pronoun resolution.

        Provides a summary of recently mentioned entities organized by type,
        useful for external pronoun resolution systems.

        Args:
            session_id: The ID of the session.
            context_turns: Number of recent turns to consider.

        Returns:
            Dictionary with pronoun resolution context including recent entities
            by type and pronoun mappings.
        """
        session = self.load_session(session_id)
        if session is None:
            return {}

        current_turn = len(session.conversation_history)
        min_turn = max(0, current_turn - context_turns)

        recent_entities = [
            entity for entity in session.entities.values()
            if entity.last_mentioned_turn >= min_turn
        ]

        entities_by_type: dict[str, list[dict[str, Any]]] = {}
        for entity in recent_entities:
            if entity.entity_type not in entities_by_type:
                entities_by_type[entity.entity_type] = []
            entities_by_type[entity.entity_type].append({
                "entity_id": entity.entity_id,
                "name": entity.name,
                "aliases": entity.aliases,
                "last_mentioned_turn": entity.last_mentioned_turn,
                "mention_count": entity.mention_count,
            })

        for entity_list in entities_by_type.values():
            entity_list.sort(key=lambda e: (e["last_mentioned_turn"], e["mention_count"]), reverse=True)

        pronoun_suggestions: dict[str, Optional[str]] = {}
        for pronoun, allowed_types in self.PRONOUN_MAP.items():
            candidates = [
                e for t in allowed_types for e in entities_by_type.get(t, [])
            ]
            if candidates:
                best = max(candidates, key=lambda e: (e["last_mentioned_turn"], e["mention_count"]))
                pronoun_suggestions[pronoun] = best["name"]
            else:
                pronoun_suggestions[pronoun] = None

        return {
            "current_turn": current_turn,
            "context_window": (min_turn, current_turn),
            "entities_by_type": entities_by_type,
            "pronoun_suggestions": pronoun_suggestions,
        }

    def clear_entities(self, session_id: str) -> bool:
        """Clear all entities from a session.

        Args:
            session_id: The ID of the session.

        Returns:
            True if successful, False if session not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return False

        session.entities.clear()
        self.save_session(session)
        return True

    def export_session(self, session_id: str) -> Optional[str]:
        """Export a session as a JSON string.

        Args:
            session_id: The ID of the session.

        Returns:
            JSON string representation of the session, or None if not found.
        """
        session = self.load_session(session_id)
        if session is None:
            return None
        return json.dumps(session.to_dict(), indent=2, ensure_ascii=False)

    def import_session(self, json_data: str) -> Optional[Session]:
        """Import a session from a JSON string.

        Args:
            json_data: JSON string representation of a session.

        Returns:
            The imported Session object, or None if import failed.
        """
        try:
            data = json.loads(json_data)
            session = Session.from_dict(data)
            self.save_session(session)
            return session
        except (json.JSONDecodeError, KeyError):
            return None
