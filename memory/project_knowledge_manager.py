"""
Project Knowledge Manager

A small application-level interface for managing verified facts about JARVIS.

Storage remains the responsibility of MemoryManager. This class validates
project-fact operations and exposes a clearer API to the rest of the application.
"""

from memory.memory_manager import MemoryManager


class ProjectKnowledgeManager:
    """Manage structured facts about the JARVIS implementation."""

    def __init__(self, memory_manager=None):
        """
        Use the supplied MemoryManager, or create the default one.

        Passing an existing instance avoids creating a second database manager
        when this class is integrated into JarvisAgent.
        """
        if memory_manager is not None and not isinstance(
            memory_manager, MemoryManager
        ):
            raise TypeError("memory_manager must be a MemoryManager instance.")

        self.memory_manager = memory_manager or MemoryManager()

    @staticmethod
    def _validate_text(field_name, value):
        """Require non-empty text and return its trimmed form."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a non-empty string.")
        return value.strip()

    def add_fact(self, category, key, value, source, verified=False):
        """
        Save a project fact.

        Existing facts with the same key are updated by MemoryManager.
        Verification is explicit and defaults to False.
        """
        category = self._validate_text("category", category)
        key = self._validate_text("key", key)
        value = self._validate_text("value", value)
        source = self._validate_text("source", source)

        if not isinstance(verified, bool):
            raise TypeError("verified must be a boolean.")

        self.memory_manager.save_project_knowledge(
            category=category,
            key=key,
            value=value,
            source=source,
            verified=verified
        )

        return self.get_fact(key)

    def get_fact(self, key):
        """Return one fact by its unique key, or None if it does not exist."""
        key = self._validate_text("key", key)
        return self.memory_manager.get_project_knowledge(key)

    def get_all_facts(self, verified_only=False):
        """Return all facts, optionally restricting results to verified facts."""
        if not isinstance(verified_only, bool):
            raise TypeError("verified_only must be a boolean.")

        return self.memory_manager.get_all_project_knowledge(
            verified_only=verified_only
        )

    def get_verified_facts(self):
        """Return only facts explicitly marked as verified."""
        return self.get_all_facts(verified_only=True)

    def set_verification(self, key, verified):
        """
        Change a fact's verification status without losing its provenance.

        The existing MemoryManager API updates a complete record, so the
        current category, value and source are read before saving the change.
        """
        key = self._validate_text("key", key)

        if not isinstance(verified, bool):
            raise TypeError("verified must be a boolean.")

        fact = self.get_fact(key)
        if fact is None:
            raise KeyError(f"No project knowledge entry exists for key: {key}")

        self.memory_manager.save_project_knowledge(
            category=fact["category"],
            key=fact["key"],
            value=fact["value"],
            source=fact["source"],
            verified=verified
        )

        return self.get_fact(key)

    def delete_fact(self, key):
        """Delete a fact by its unique key; return True if it existed."""
        key = self._validate_text("key", key)
        return self.memory_manager.delete_project_knowledge(key)
