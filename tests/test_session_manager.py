"""Tests for the ANDES chatbot Session Manager module."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from andes_chatbot.session_manager import (
    SessionManager,
    Session,
    ConversationTurn,
    EntityReference,
)


class TestSessionManager(unittest.TestCase):
    """Test cases for SessionManager class."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_directory_creation(self):
        """Test that the sessions directory is created."""
        new_temp_dir = os.path.join(self.temp_dir, "nested", "sessions")
        manager = SessionManager(base_dir=new_temp_dir)
        self.assertTrue(os.path.exists(new_temp_dir))

    def test_create_session(self):
        """Test session creation."""
        session = self.manager.create_session()
        self.assertIsNotNone(session)
        self.assertIsNotNone(session.session_id)
        self.assertIsNotNone(session.created_at)
        self.assertEqual(session.conversation_history, [])
        self.assertEqual(session.entities, {})

    def test_create_session_with_custom_id(self):
        """Test session creation with custom ID."""
        custom_id = "my-custom-session-id"
        session = self.manager.create_session(session_id=custom_id)
        self.assertEqual(session.session_id, custom_id)

    def test_create_session_with_metadata(self):
        """Test session creation with metadata."""
        metadata = {"user_id": "user123", "channel": "web"}
        session = self.manager.create_session(metadata=metadata)
        self.assertEqual(session.metadata, metadata)

    def test_save_and_load_session(self):
        """Test session persistence."""
        session = self.manager.create_session()
        session_id = session.session_id

        new_manager = SessionManager(base_dir=self.temp_dir)
        loaded_session = new_manager.load_session(session_id)

        self.assertIsNotNone(loaded_session)
        self.assertEqual(loaded_session.session_id, session_id)

    def test_get_session(self):
        """Test session retrieval by ID."""
        session = self.manager.create_session()
        retrieved = self.manager.get_session(session.session_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.session_id, session.session_id)

    def test_get_nonexistent_session(self):
        """Test retrieval of non-existent session."""
        result = self.manager.get_session("nonexistent-id")
        self.assertIsNone(result)

    def test_delete_session(self):
        """Test session deletion."""
        session = self.manager.create_session()
        session_id = session.session_id

        result = self.manager.delete_session(session_id)
        self.assertTrue(result)

        loaded = self.manager.load_session(session_id)
        self.assertIsNone(loaded)

    def test_delete_nonexistent_session(self):
        """Test deletion of non-existent session."""
        result = self.manager.delete_session("nonexistent-id")
        self.assertFalse(result)

    def test_list_sessions(self):
        """Test listing all sessions."""
        self.manager.create_session(session_id="session-1")
        self.manager.create_session(session_id="session-2")
        self.manager.create_session(session_id="session-3")

        sessions = self.manager.list_sessions()
        self.assertEqual(len(sessions), 3)
        session_ids = [s["session_id"] for s in sessions]
        self.assertIn("session-1", session_ids)
        self.assertIn("session-2", session_ids)
        self.assertIn("session-3", session_ids)

    def test_list_sessions_empty(self):
        """Test listing sessions when none exist."""
        sessions = self.manager.list_sessions()
        self.assertEqual(len(sessions), 0)


class TestContextManagement(unittest.TestCase):
    """Test cases for context save/load functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)
        self.session = self.manager.create_session()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_save_context(self):
        """Test saving context."""
        context = {"topic": "weather", "location": "Seattle"}
        result = self.manager.save_context(self.session.session_id, context)
        self.assertTrue(result)

    def test_load_context(self):
        """Test loading context."""
        context = {"topic": "weather", "location": "Seattle"}
        self.manager.save_context(self.session.session_id, context)

        loaded_context = self.manager.load_context(self.session.session_id)
        self.assertEqual(loaded_context, context)

    def test_context_persistence(self):
        """Test that context persists across manager instances."""
        context = {"topic": "weather", "location": "Seattle"}
        self.manager.save_context(self.session.session_id, context)

        new_manager = SessionManager(base_dir=self.temp_dir)
        loaded_context = new_manager.load_context(self.session.session_id)
        self.assertEqual(loaded_context, context)

    def test_update_context(self):
        """Test updating existing context."""
        initial_context = {"topic": "weather"}
        self.manager.save_context(self.session.session_id, initial_context)

        update_context = {"location": "Seattle"}
        self.manager.save_context(self.session.session_id, update_context)

        loaded = self.manager.load_context(self.session.session_id)
        self.assertEqual(loaded["topic"], "weather")
        self.assertEqual(loaded["location"], "Seattle")

    def test_save_context_nonexistent_session(self):
        """Test saving context to non-existent session."""
        result = self.manager.save_context("nonexistent", {"key": "value"})
        self.assertFalse(result)

    def test_load_context_nonexistent_session(self):
        """Test loading context from non-existent session."""
        result = self.manager.load_context("nonexistent")
        self.assertIsNone(result)


class TestConversationHistory(unittest.TestCase):
    """Test cases for conversation history management."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)
        self.session = self.manager.create_session()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_conversation_turn(self):
        """Test adding a conversation turn."""
        turn = self.manager.add_conversation_turn(
            self.session.session_id,
            role="user",
            content="Hello, how are you?",
        )
        self.assertIsNotNone(turn)
        self.assertEqual(turn.turn_id, 0)
        self.assertEqual(turn.role, "user")
        self.assertEqual(turn.content, "Hello, how are you?")

    def test_add_multiple_turns(self):
        """Test adding multiple conversation turns."""
        self.manager.add_conversation_turn(
            self.session.session_id, role="user", content="Hi"
        )
        self.manager.add_conversation_turn(
            self.session.session_id, role="assistant", content="Hello!"
        )
        self.manager.add_conversation_turn(
            self.session.session_id, role="user", content="How are you?"
        )

        history = self.manager.get_conversation_history(self.session.session_id)
        self.assertEqual(len(history), 3)
        self.assertEqual(history[0].turn_id, 0)
        self.assertEqual(history[1].turn_id, 1)
        self.assertEqual(history[2].turn_id, 2)

    def test_get_conversation_history_with_limit(self):
        """Test getting limited conversation history."""
        for i in range(10):
            self.manager.add_conversation_turn(
                self.session.session_id,
                role="user" if i % 2 == 0 else "assistant",
                content=f"Message {i}",
            )

        history = self.manager.get_conversation_history(self.session.session_id, limit=3)
        self.assertEqual(len(history), 3)
        self.assertEqual(history[0].content, "Message 7")
        self.assertEqual(history[2].content, "Message 9")

    def test_add_turn_with_entities(self):
        """Test adding turn with entity mentions."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="John",
            entity_type="person",
            entity_id="john-entity",
        )

        turn = self.manager.add_conversation_turn(
            self.session.session_id,
            role="user",
            content="John is my friend",
            entities_mentioned=["john-entity"],
        )

        self.assertIn("john-entity", turn.entities_mentioned)

    def test_add_turn_nonexistent_session(self):
        """Test adding turn to non-existent session."""
        result = self.manager.add_conversation_turn(
            "nonexistent", role="user", content="Hello"
        )
        self.assertIsNone(result)

    def test_get_history_nonexistent_session(self):
        """Test getting history from non-existent session."""
        result = self.manager.get_conversation_history("nonexistent")
        self.assertIsNone(result)


class TestEntityManagement(unittest.TestCase):
    """Test cases for entity tracking and pronoun resolution."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)
        self.session = self.manager.create_session()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_add_entity(self):
        """Test adding an entity."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="John Smith",
            entity_type="person",
        )
        self.assertIsNotNone(entity)
        self.assertEqual(entity.name, "John Smith")
        self.assertEqual(entity.entity_type, "person")

    def test_add_entity_with_custom_id(self):
        """Test adding an entity with custom ID."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="Seattle",
            entity_type="location",
            entity_id="seattle-loc",
        )
        self.assertEqual(entity.entity_id, "seattle-loc")

    def test_add_entity_with_aliases(self):
        """Test adding an entity with aliases."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="John Smith",
            entity_type="person",
            aliases=["John", "Mr. Smith", "JS"],
        )
        self.assertEqual(entity.aliases, ["John", "Mr. Smith", "JS"])

    def test_add_entity_with_attributes(self):
        """Test adding an entity with attributes."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="Laptop",
            entity_type="object",
            attributes={"color": "silver", "brand": "Dell"},
        )
        self.assertEqual(entity.attributes["color"], "silver")
        self.assertEqual(entity.attributes["brand"], "Dell")

    def test_get_entity(self):
        """Test retrieving an entity by ID."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="Test Entity",
            entity_type="concept",
            entity_id="test-entity",
        )

        retrieved = self.manager.get_entity(self.session.session_id, "test-entity")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.name, "Test Entity")

    def test_get_nonexistent_entity(self):
        """Test retrieving non-existent entity."""
        result = self.manager.get_entity(self.session.session_id, "nonexistent")
        self.assertIsNone(result)

    def test_update_entity(self):
        """Test updating an entity."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="Original Name",
            entity_type="person",
            entity_id="test-person",
        )

        updated = self.manager.update_entity(
            self.session.session_id,
            entity_id="test-person",
            name="Updated Name",
            aliases=["Nick"],
            attributes={"age": 30},
        )

        self.assertEqual(updated.name, "Updated Name")
        self.assertEqual(updated.aliases, ["Nick"])
        self.assertEqual(updated.attributes["age"], 30)

    def test_get_entities_by_type(self):
        """Test getting entities by type."""
        self.manager.add_entity(
            self.session.session_id, name="John", entity_type="person"
        )
        self.manager.add_entity(
            self.session.session_id, name="Jane", entity_type="person"
        )
        self.manager.add_entity(
            self.session.session_id, name="Laptop", entity_type="object"
        )

        persons = self.manager.get_entities_by_type(self.session.session_id, "person")
        self.assertEqual(len(persons), 2)

        objects = self.manager.get_entities_by_type(self.session.session_id, "object")
        self.assertEqual(len(objects), 1)

    def test_clear_entities(self):
        """Test clearing all entities."""
        self.manager.add_entity(
            self.session.session_id, name="Entity1", entity_type="concept"
        )
        self.manager.add_entity(
            self.session.session_id, name="Entity2", entity_type="concept"
        )

        result = self.manager.clear_entities(self.session.session_id)
        self.assertTrue(result)

        session = self.manager.get_session(self.session.session_id)
        self.assertEqual(len(session.entities), 0)


class TestPronounResolution(unittest.TestCase):
    """Test cases for pronoun resolution functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)
        self.session = self.manager.create_session()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_resolve_pronoun_it(self):
        """Test resolving 'it' pronoun."""
        self.manager.add_entity(
            self.session.session_id,
            name="Laptop",
            entity_type="object",
            entity_id="laptop",
        )

        resolved = self.manager.resolve_pronoun(self.session.session_id, "it")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "Laptop")

    def test_resolve_pronoun_they(self):
        """Test resolving 'they' pronoun."""
        self.manager.add_entity(
            self.session.session_id,
            name="Team",
            entity_type="organization",
            entity_id="team",
        )

        resolved = self.manager.resolve_pronoun(self.session.session_id, "they")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "Team")

    def test_resolve_pronoun_he(self):
        """Test resolving 'he' pronoun."""
        self.manager.add_entity(
            self.session.session_id,
            name="John",
            entity_type="person",
            entity_id="john",
        )

        resolved = self.manager.resolve_pronoun(self.session.session_id, "he")
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.name, "John")

    def test_resolve_pronoun_prefers_recent(self):
        """Test that pronoun resolution prefers recently mentioned entities."""
        self.manager.add_entity(
            self.session.session_id,
            name="Old Laptop",
            entity_type="object",
            entity_id="old-laptop",
        )

        self.manager.add_conversation_turn(
            self.session.session_id, role="user", content="Turn 1"
        )

        self.manager.add_entity(
            self.session.session_id,
            name="New Laptop",
            entity_type="object",
            entity_id="new-laptop",
        )

        resolved = self.manager.resolve_pronoun(self.session.session_id, "it")
        self.assertEqual(resolved.name, "New Laptop")

    def test_resolve_pronoun_unknown(self):
        """Test resolving unknown pronoun."""
        resolved = self.manager.resolve_pronoun(self.session.session_id, "xyzabc")
        self.assertIsNone(resolved)

    def test_resolve_pronoun_no_matching_type(self):
        """Test resolving pronoun with no matching entity type."""
        self.manager.add_entity(
            self.session.session_id,
            name="Laptop",
            entity_type="object",
            entity_id="laptop",
        )

        resolved = self.manager.resolve_pronoun(self.session.session_id, "he")
        self.assertIsNone(resolved)

    def test_get_pronoun_resolution_context(self):
        """Test getting pronoun resolution context."""
        self.manager.add_entity(
            self.session.session_id,
            name="John",
            entity_type="person",
            entity_id="john",
        )
        self.manager.add_entity(
            self.session.session_id,
            name="Laptop",
            entity_type="object",
            entity_id="laptop",
        )

        context = self.manager.get_pronoun_resolution_context(self.session.session_id)

        self.assertIn("entities_by_type", context)
        self.assertIn("pronoun_suggestions", context)
        self.assertIn("person", context["entities_by_type"])
        self.assertIn("object", context["entities_by_type"])

    def test_entity_mention_tracking(self):
        """Test that entity mentions update correctly."""
        entity = self.manager.add_entity(
            self.session.session_id,
            name="John",
            entity_type="person",
            entity_id="john",
        )
        self.assertEqual(entity.mention_count, 1)

        self.manager.add_conversation_turn(
            self.session.session_id,
            role="user",
            content="John said something",
            entities_mentioned=["john"],
        )

        updated_entity = self.manager.get_entity(self.session.session_id, "john")
        self.assertEqual(updated_entity.mention_count, 2)


class TestSessionExportImport(unittest.TestCase):
    """Test cases for session export/import functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.manager = SessionManager(base_dir=self.temp_dir)
        self.session = self.manager.create_session()

    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_export_session(self):
        """Test exporting a session as JSON."""
        self.manager.add_conversation_turn(
            self.session.session_id, role="user", content="Hello"
        )
        self.manager.add_entity(
            self.session.session_id, name="Test", entity_type="concept"
        )

        json_str = self.manager.export_session(self.session.session_id)
        self.assertIsNotNone(json_str)

        data = json.loads(json_str)
        self.assertEqual(data["session_id"], self.session.session_id)
        self.assertEqual(len(data["conversation_history"]), 1)
        self.assertEqual(len(data["entities"]), 1)

    def test_export_nonexistent_session(self):
        """Test exporting non-existent session."""
        result = self.manager.export_session("nonexistent")
        self.assertIsNone(result)

    def test_import_session(self):
        """Test importing a session from JSON."""
        json_data = json.dumps({
            "session_id": "imported-session",
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T00:00:00Z",
            "conversation_history": [
                {
                    "turn_id": 0,
                    "role": "user",
                    "content": "Imported message",
                    "timestamp": "2024-01-01T00:00:00Z",
                    "entities_mentioned": [],
                    "metadata": {},
                }
            ],
            "context": {"imported": True},
            "entities": {},
            "metadata": {},
        })

        imported = self.manager.import_session(json_data)
        self.assertIsNotNone(imported)
        self.assertEqual(imported.session_id, "imported-session")
        self.assertEqual(len(imported.conversation_history), 1)

    def test_import_invalid_json(self):
        """Test importing invalid JSON."""
        result = self.manager.import_session("not valid json")
        self.assertIsNone(result)


class TestDataclasses(unittest.TestCase):
    """Test cases for dataclass serialization."""

    def test_entity_reference_to_dict(self):
        """Test EntityReference serialization."""
        entity = EntityReference(
            entity_id="test-id",
            name="Test Entity",
            entity_type="concept",
            aliases=["alias1"],
            last_mentioned_turn=5,
            mention_count=3,
            attributes={"key": "value"},
        )

        data = entity.to_dict()
        self.assertEqual(data["entity_id"], "test-id")
        self.assertEqual(data["name"], "Test Entity")
        self.assertEqual(data["attributes"]["key"], "value")

    def test_entity_reference_from_dict(self):
        """Test EntityReference deserialization."""
        data = {
            "entity_id": "test-id",
            "name": "Test Entity",
            "entity_type": "concept",
            "aliases": ["alias1"],
            "last_mentioned_turn": 5,
            "mention_count": 3,
            "attributes": {"key": "value"},
        }

        entity = EntityReference.from_dict(data)
        self.assertEqual(entity.entity_id, "test-id")
        self.assertEqual(entity.name, "Test Entity")

    def test_conversation_turn_to_dict(self):
        """Test ConversationTurn serialization."""
        turn = ConversationTurn(
            turn_id=0,
            role="user",
            content="Hello",
            timestamp="2024-01-01T00:00:00Z",
            entities_mentioned=["entity1"],
            metadata={"key": "value"},
        )

        data = turn.to_dict()
        self.assertEqual(data["turn_id"], 0)
        self.assertEqual(data["content"], "Hello")

    def test_conversation_turn_from_dict(self):
        """Test ConversationTurn deserialization."""
        data = {
            "turn_id": 0,
            "role": "user",
            "content": "Hello",
            "timestamp": "2024-01-01T00:00:00Z",
            "entities_mentioned": ["entity1"],
            "metadata": {"key": "value"},
        }

        turn = ConversationTurn.from_dict(data)
        self.assertEqual(turn.turn_id, 0)
        self.assertEqual(turn.content, "Hello")

    def test_session_to_dict(self):
        """Test Session serialization."""
        session = Session(
            session_id="test-session",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T00:00:00Z",
        )

        data = session.to_dict()
        self.assertEqual(data["session_id"], "test-session")

    def test_session_from_dict(self):
        """Test Session deserialization."""
        data = {
            "session_id": "test-session",
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T00:00:00Z",
            "conversation_history": [],
            "context": {},
            "entities": {},
            "metadata": {},
        }

        session = Session.from_dict(data)
        self.assertEqual(session.session_id, "test-session")


if __name__ == "__main__":
    unittest.main()
