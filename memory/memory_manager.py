
import sqlite3
import json
import math
import hashlib

from pathlib import Path
from contextlib import contextmanager


class MemoryManager:

    def __init__(self):

        self.database_path = Path("data/jarvis.db")

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.initialize_database()

    # ==================================================
    # DATABASE CONNECTION MANAGEMENT
    # ==================================================

    @contextmanager
    def _database_connection(self):

        """
        Manage SQLite connection lifecycle.

        Commit on success, roll back on failure,
        and always close the connection.
        """

        connection = sqlite3.connect(self.database_path)

        try:

            connection.execute("PRAGMA foreign_keys = ON")

            yield connection

        except BaseException:

            connection.rollback()
            raise

        else:

            connection.commit()

        finally:

            connection.close()

    # ==================================================
    # DATABASE INITIALIZATION
    # ==================================================

    def initialize_database(self):

        with self._database_connection() as connection:

            # Existing persistent-memory table.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS memories (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    key TEXT NOT NULL UNIQUE,

                    value TEXT NOT NULL

                )
            """)

            # Existing conversation sessions.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversations (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    title TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    updated_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP

                )
            """)

            # Existing archived messages.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_messages (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    conversation_id INTEGER NOT NULL,

                    role TEXT NOT NULL
                        CHECK(role IN ('user', 'assistant')),

                    content TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE

                )
            """)

            # Existing chronological index.
            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_conversation_messages_conversation_id

                ON conversation_messages(conversation_id, id)
            """)

            # New semantic embedding storage.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversation_embeddings (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    conversation_id INTEGER NOT NULL,

                    user_message_id INTEGER NOT NULL UNIQUE,

                    assistant_message_id INTEGER NOT NULL UNIQUE,

                    model TEXT NOT NULL,

                    dimensions INTEGER NOT NULL
                        CHECK(dimensions > 0),

                    embedding TEXT NOT NULL,

                    content_hash TEXT NOT NULL,

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (user_message_id)
                        REFERENCES conversation_messages(id)
                        ON DELETE CASCADE,

                    FOREIGN KEY (assistant_message_id)
                        REFERENCES conversation_messages(id)
                        ON DELETE CASCADE,

                    UNIQUE(user_message_id, assistant_message_id, model)

                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_conversation_embeddings_model

                ON conversation_embeddings(model)
            """)

            # Verified, structured facts about the JARVIS project.
            # This is intentionally separate from personal memories and
            # historical conversation messages.
            connection.execute("""
                CREATE TABLE IF NOT EXISTS project_knowledge (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    category TEXT NOT NULL,

                    key TEXT NOT NULL UNIQUE,

                    value TEXT NOT NULL,

                    source TEXT NOT NULL,

                    verified INTEGER NOT NULL DEFAULT 0
                        CHECK(verified IN (0, 1)),

                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    updated_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP

                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_project_knowledge_category_verified

                ON project_knowledge(category, verified)
            """)

    # ==================================================
    # EXISTING PERSISTENT MEMORY METHODS
    # ==================================================

    def save_memory(self, key, value):

        with self._database_connection() as connection:

            connection.execute("""
                INSERT INTO memories (key, value)

                VALUES (?, ?)

                ON CONFLICT(key)

                DO UPDATE SET value = excluded.value

            """, (key, value))

    def get_memory(self, key):

        with self._database_connection() as connection:

            cursor = connection.execute(
                "SELECT value FROM memories WHERE key = ?",
                (key,)
            )

            result = cursor.fetchone()

            if result:
                return result[0]

            return None

    def get_all_memories(self):

        with self._database_connection() as connection:

            cursor = connection.execute(
                "SELECT key, value FROM memories"
            )

            return cursor.fetchall()

    def memory_exists(self, key):

        with self._database_connection() as connection:

            cursor = connection.execute(
                "SELECT 1 FROM memories WHERE key = ?",
                (key,)
            )

            return cursor.fetchone() is not None

    def delete_memory(self, key):

        with self._database_connection() as connection:

            connection.execute(
                "DELETE FROM memories WHERE key = ?",
                (key,)
            )

    # ==================================================
    # CONVERSATION ARCHIVE METHODS
    # ==================================================

    def create_conversation(self, title):

        """
        Create a new conversation session.

        Returns:
            int: ID of the newly created conversation.
        """

        with self._database_connection() as connection:

            cursor = connection.execute(
                """
                INSERT INTO conversations (title)
                VALUES (?)
                """,
                (title,)
            )

            return cursor.lastrowid

    def save_conversation_turn(
        self,
        conversation_id,
        user_content,
        assistant_content
    ):

        """
        Save a complete user/assistant turn atomically.

        Both messages and the conversation timestamp
        are committed together.
        """

        with self._database_connection() as connection:

            connection.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id,
                    role,
                    content
                )

                VALUES (?, 'user', ?)

                """,
                (conversation_id, user_content)
            )

            connection.execute(
                """
                INSERT INTO conversation_messages (
                    conversation_id,
                    role,
                    content
                )

                VALUES (?, 'assistant', ?)

                """,
                (conversation_id, assistant_content)
            )

            connection.execute(
                """
                UPDATE conversations

                SET updated_at = CURRENT_TIMESTAMP

                WHERE id = ?

                """,
                (conversation_id,)
            )

    def get_conversation_messages(self, conversation_id):

        """
        Retrieve messages in chronological order.

        Returns:
            List of (role, content) tuples.
        """

        with self._database_connection() as connection:

            cursor = connection.execute(
                """
                SELECT role, content

                FROM conversation_messages

                WHERE conversation_id = ?

                ORDER BY id ASC

                """,
                (conversation_id,)
            )

            return cursor.fetchall()

    def get_conversations(self):

        """
        Retrieve all conversation sessions.

        Returns:
            List of (id, title, created_at, updated_at) tuples.
        """

        with self._database_connection() as connection:

            cursor = connection.execute(
                """
                SELECT id, title, created_at, updated_at

                FROM conversations

                ORDER BY id ASC

                """
            )

            return cursor.fetchall()

    def get_all_conversation_messages(self):

        """
        Retrieve all archived conversation messages.

        Returns:
            (conversation_id, title, role, content)
        """

        with self._database_connection() as connection:

            cursor = connection.execute("""
                SELECT
                    conversations.id,
                    conversations.title,
                    conversation_messages.role,
                    conversation_messages.content

                FROM conversations

                INNER JOIN conversation_messages

                    ON conversations.id =
                       conversation_messages.conversation_id

                ORDER BY conversation_messages.id ASC

            """)

            return cursor.fetchall()

    # ==================================================
    # SEMANTIC MEMORY: CONTENT HASHING
    # ==================================================

    @staticmethod
    def _calculate_content_hash(user_content, assistant_content):

        """
        Generate a SHA-256 fingerprint for a complete turn.

        If either message changes, the hash changes.
        """

        combined_content = (
            user_content + "\n" + assistant_content
        )

        return hashlib.sha256(
            combined_content.encode("utf-8")
        ).hexdigest()

    # ==================================================
    # SEMANTIC MEMORY: GET COMPLETE TURNS
    # ==================================================

    def get_conversation_turns_for_embedding(self):

        """
        Retrieve complete adjacent user-assistant turns.

        Returns dictionaries containing:

            conversation_id
            title
            user_message_id
            assistant_message_id
            user_content
            assistant_content
            content_hash

        """

        with self._database_connection() as connection:

            cursor = connection.execute("""
                SELECT
                    u.conversation_id,
                    c.title,

                    u.id AS user_message_id,

                    a.id AS assistant_message_id,

                    u.content AS user_content,

                    a.content AS assistant_content

                FROM conversation_messages AS u

                INNER JOIN conversations AS c

                    ON c.id = u.conversation_id

                INNER JOIN conversation_messages AS a

                    ON a.conversation_id = u.conversation_id

                    AND a.id = (

                        SELECT MIN(next_message.id)

                        FROM conversation_messages AS next_message

                        WHERE
                            next_message.conversation_id =
                                u.conversation_id

                            AND next_message.id > u.id

                    )

                WHERE
                    u.role = 'user'

                    AND a.role = 'assistant'

                ORDER BY u.id ASC

            """)

            rows = cursor.fetchall()

        turns = []

        for row in rows:

            (
                conversation_id,
                title,
                user_message_id,
                assistant_message_id,
                user_content,
                assistant_content
            ) = row

            content_hash = self._calculate_content_hash(
                user_content,
                assistant_content
            )

            turns.append({

                "conversation_id": conversation_id,

                "title": title,

                "user_message_id": user_message_id,

                "assistant_message_id": assistant_message_id,

                "user_content": user_content,

                "assistant_content": assistant_content,

                "content_hash": content_hash

            })

        return turns

    # ==================================================
    # SEMANTIC MEMORY: SAVE EMBEDDING
    # ==================================================

    def save_conversation_embedding(
        self,
        conversation_id,
        user_message_id,
        assistant_message_id,
        user_content,
        assistant_content,
        model,
        embedding
    ):

        """
        Store one embedding for a complete conversation turn.

        Existing embedding for the same user message and
        model is updated instead of duplicated.
        """

        if not isinstance(embedding, (list, tuple)) or not embedding:

            raise ValueError(
                "Embedding must be a non-empty numerical vector."
            )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in embedding
        ):

            raise ValueError(
                "Embedding contains invalid numerical values."
            )

        if not isinstance(model, str) or not model.strip():

            raise ValueError(
                "Model name must be a non-empty string."
            )

        dimensions = len(embedding)

        serialized_embedding = json.dumps(
            list(embedding),
            separators=(",", ":")
        )

        content_hash = self._calculate_content_hash(
            user_content,
            assistant_content
        )

        with self._database_connection() as connection:

            # Verify that both messages belong to the specified
            # conversation and have the expected roles/content.

            cursor = connection.execute(
                """
                SELECT
                    u.content,
                    a.content

                FROM conversation_messages AS u

                INNER JOIN conversation_messages AS a

                    ON a.conversation_id = u.conversation_id

                WHERE
                    u.id = ?

                    AND a.id = ?

                    AND u.conversation_id = ?

                    AND u.role = 'user'

                    AND a.role = 'assistant'

                """,
                (
                    user_message_id,
                    assistant_message_id,
                    conversation_id
                )
            )

            stored_messages = cursor.fetchone()

            if stored_messages is None:

                raise ValueError(
                    "The supplied message IDs do not identify "
                    "a valid user-assistant turn."
                )

            if stored_messages != (
                user_content,
                assistant_content
            ):

                raise ValueError(
                    "Supplied content does not match archived messages."
                )

            # Store or update the embedding.

            connection.execute(
                """
                INSERT INTO conversation_embeddings (

                    conversation_id,

                    user_message_id,

                    assistant_message_id,

                    model,

                    dimensions,

                    embedding,

                    content_hash

                )

                VALUES (?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(user_message_id, assistant_message_id, model)

                DO UPDATE SET

                    conversation_id = excluded.conversation_id,

                    dimensions = excluded.dimensions,

                    embedding = excluded.embedding,

                    content_hash = excluded.content_hash,

                    created_at = CURRENT_TIMESTAMP

                """,
                (
                    conversation_id,
                    user_message_id,
                    assistant_message_id,
                    model,
                    dimensions,
                    serialized_embedding,
                    content_hash
                )
            )

    # ==================================================
    # SEMANTIC MEMORY: RETRIEVE EMBEDDINGS
    # ==================================================

    def get_conversation_embeddings(self, model=None):

        """
        Retrieve stored conversation embeddings.

        If model is supplied, only embeddings from that
        model are returned.

        Returns dictionaries containing original turn data
        and the deserialized numerical vector.
        """

        with self._database_connection() as connection:

            if model is None:

                cursor = connection.execute("""
                    SELECT

                        e.id,

                        e.conversation_id,

                        c.title,

                        e.user_message_id,

                        e.assistant_message_id,

                        u.content,

                        a.content,

                        e.model,

                        e.dimensions,

                        e.embedding,

                        e.content_hash

                    FROM conversation_embeddings AS e

                    INNER JOIN conversations AS c

                        ON c.id = e.conversation_id

                    INNER JOIN conversation_messages AS u

                        ON u.id = e.user_message_id

                    INNER JOIN conversation_messages AS a

                        ON a.id = e.assistant_message_id

                    ORDER BY e.id ASC

                """)

            else:

                cursor = connection.execute("""
                    SELECT

                        e.id,

                        e.conversation_id,

                        c.title,

                        e.user_message_id,

                        e.assistant_message_id,

                        u.content,

                        a.content,

                        e.model,

                        e.dimensions,

                        e.embedding,

                        e.content_hash

                    FROM conversation_embeddings AS e

                    INNER JOIN conversations AS c

                        ON c.id = e.conversation_id

                    INNER JOIN conversation_messages AS u

                        ON u.id = e.user_message_id

                    INNER JOIN conversation_messages AS a

                        ON a.id = e.assistant_message_id

                    WHERE e.model = ?

                    ORDER BY e.id ASC

                """, (model,))

            rows = cursor.fetchall()

        results = []

        for row in rows:

            (
                embedding_id,
                conversation_id,
                title,
                user_message_id,
                assistant_message_id,
                user_content,
                assistant_content,
                stored_model,
                dimensions,
                serialized_embedding,
                content_hash
            ) = row

            vector = json.loads(serialized_embedding)

            results.append({

                "id": embedding_id,

                "conversation_id": conversation_id,

                "title": title,

                "user_message_id": user_message_id,

                "assistant_message_id": assistant_message_id,

                "user_content": user_content,

                "assistant_content": assistant_content,

                "model": stored_model,

                "dimensions": dimensions,

                "embedding": vector,

                "content_hash": content_hash

            })

        return results

    # ==================================================
    # SEMANTIC MEMORY: CHECK INDEXING STATUS
    # ==================================================

    def get_unembedded_conversation_turns(self, model):

        """
        Return turns that do not have a current embedding
        for the specified model.

        Changed conversation content is detected using
        the SHA-256 content hash.
        """

        if not isinstance(model, str) or not model.strip():

            raise ValueError(
                "Model name must be a non-empty string."
            )

        turns = self.get_conversation_turns_for_embedding()

        with self._database_connection() as connection:

            cursor = connection.execute(
                """
                SELECT
                    user_message_id,
                    assistant_message_id,
                    content_hash

                FROM conversation_embeddings

                WHERE model = ?

                """,
                (model,)
            )

            existing_records = cursor.fetchall()

        indexed = {

            (user_id, assistant_id): content_hash

            for user_id, assistant_id, content_hash
            in existing_records

        }

        unembedded_turns = []

        for turn in turns:

            key = (
                turn["user_message_id"],
                turn["assistant_message_id"]
            )

            existing_hash = indexed.get(key)

            if existing_hash != turn["content_hash"]:

                unembedded_turns.append(turn)

        return unembedded_turns


    # ==================================================
    # VERIFIED PROJECT KNOWLEDGE METHODS
    # ==================================================

    @staticmethod
    def _validate_project_knowledge_text(field_name, value):
        """Validate a required text field for project knowledge."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Project knowledge {field_name} must be a non-empty string."
            )
        return value.strip()

    def save_project_knowledge(
        self,
        category,
        key,
        value,
        source,
        verified=False
    ):
        """Insert or update one project fact, retaining its provenance."""
        category = self._validate_project_knowledge_text("category", category)
        key = self._validate_project_knowledge_text("key", key)
        value = self._validate_project_knowledge_text("value", value)
        source = self._validate_project_knowledge_text("source", source)

        if not isinstance(verified, bool):
            raise TypeError("verified must be a boolean.")

        with self._database_connection() as connection:
            connection.execute(
                """
                INSERT INTO project_knowledge (
                    category,
                    key,
                    value,
                    source,
                    verified
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key)
                DO UPDATE SET
                    category = excluded.category,
                    value = excluded.value,
                    source = excluded.source,
                    verified = excluded.verified,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (category, key, value, source, int(verified))
            )

    def get_project_knowledge(self, key):
        """Return one project fact by its unique key, or None."""
        key = self._validate_project_knowledge_text("key", key)

        with self._database_connection() as connection:
            cursor = connection.execute(
                """
                SELECT category, key, value, source, verified,
                       created_at, updated_at
                FROM project_knowledge
                WHERE key = ?
                """,
                (key,)
            )
            row = cursor.fetchone()

        if row is None:
            return None

        return {
            "category": row[0],
            "key": row[1],
            "value": row[2],
            "source": row[3],
            "verified": bool(row[4]),
            "created_at": row[5],
            "updated_at": row[6]
        }

    def get_all_project_knowledge(self, verified_only=False):
        """Return project facts as dictionaries, optionally verified only."""
        if not isinstance(verified_only, bool):
            raise TypeError("verified_only must be a boolean.")

        query = """
            SELECT category, key, value, source, verified,
                   created_at, updated_at
            FROM project_knowledge
        """
        parameters = ()

        if verified_only:
            query += " WHERE verified = 1"

        query += " ORDER BY category ASC, key ASC"

        with self._database_connection() as connection:
            cursor = connection.execute(query, parameters)
            rows = cursor.fetchall()

        return [
            {
                "category": row[0],
                "key": row[1],
                "value": row[2],
                "source": row[3],
                "verified": bool(row[4]),
                "created_at": row[5],
                "updated_at": row[6]
            }
            for row in rows
        ]

    def delete_project_knowledge(self, key):
        """Delete a project fact by key. Return True if a row was deleted."""
        key = self._validate_project_knowledge_text("key", key)

        with self._database_connection() as connection:
            cursor = connection.execute(
                "DELETE FROM project_knowledge WHERE key = ?",
                (key,)
            )
            return cursor.rowcount > 0
