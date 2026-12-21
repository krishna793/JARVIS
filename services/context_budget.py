
import math


class ContextBudgetManager:
    """
    Manages the estimated token budget of messages sent to an LLM.

    Uses character count as an approximation, not an exact tokenizer.

    Priority:
        1. First system message.
        2. Latest user message.
        3. Recent complete user-assistant exchanges.
        4. Additional system context, using reserved budget.
        5. Other optional messages.

    A portion of the total budget is reserved for additional system
    context, such as retrieved memories.

    Historical exchanges are included or excluded as complete pairs.
    Original messages are never modified.
    """

    SYSTEM_CONTEXT_RESERVE_RATIO = 0.25

    def __init__(self, max_tokens=4096, chars_per_token=4):

        if max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero.")

        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be greater than zero.")

        self.max_tokens = max_tokens
        self.chars_per_token = chars_per_token

    def estimate_tokens(self, text):

        if not text:
            return 0

        return math.ceil(
            len(text) / self.chars_per_token
        )

    def _message_tokens(self, message):

        role = message.get("role", "")
        content = message.get("content", "")

        return self.estimate_tokens(
            f"{role} {content}"
        )

    def estimate_messages_tokens(self, messages):

        return sum(
            self._message_tokens(message)
            for message in messages
        )

    def fit_messages(self, messages):

        if not messages:
            return []

        # --------------------------------------------------
        # 1. Identify mandatory messages.
        # --------------------------------------------------

        system_indices = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "system"
        ]

        user_indices = [
            index
            for index, message in enumerate(messages)
            if message.get("role") == "user"
        ]

        first_system_index = (
            system_indices[0]
            if system_indices
            else None
        )

        latest_user_index = (
            user_indices[-1]
            if user_indices
            else None
        )

        required_indices = set()

        if first_system_index is not None:
            required_indices.add(first_system_index)

        if latest_user_index is not None:
            required_indices.add(latest_user_index)

        selected_indices = set(required_indices)

        used_tokens = sum(
            self._message_tokens(messages[index])
            for index in required_indices
        )

        # --------------------------------------------------
        # 2. Reserve part of the budget for retrieved context.
        # --------------------------------------------------

        reserved_context_tokens = int(
            self.max_tokens
            * self.SYSTEM_CONTEXT_RESERVE_RATIO
        )

        history_budget = (
            self.max_tokens - reserved_context_tokens
        )

        # Mandatory messages are preserved even if they exceed
        # the history budget. Optional history must fit within it.

        # --------------------------------------------------
        # 3. Select recent complete exchanges.
        # --------------------------------------------------

        history_end = (
            latest_user_index
            if latest_user_index is not None
            else len(messages)
        )

        processed_indices = set(required_indices)

        for index in range(history_end - 1, 0, -1):

            if index in processed_indices:
                continue

            message = messages[index]

            if message.get("role") != "assistant":
                continue

            previous_index = index - 1

            if previous_index < 0:
                continue

            previous_message = messages[previous_index]

            if previous_message.get("role") != "user":
                continue

            pair_indices = (
                previous_index,
                index
            )

            if any(
                pair_index in processed_indices
                for pair_index in pair_indices
            ):
                continue

            pair_tokens = sum(
                self._message_tokens(messages[pair_index])
                for pair_index in pair_indices
            )

            # Include both messages or neither.
            if used_tokens + pair_tokens <= history_budget:

                selected_indices.update(pair_indices)
                processed_indices.update(pair_indices)

                used_tokens += pair_tokens

            else:
                # This exchange does not fit.
                # Stop here instead of selecting older exchanges.
                 break

        # --------------------------------------------------
        # 4. Add additional system context.
        # --------------------------------------------------

        # This includes retrieved memories and archived exchanges.
        # It can use the reserved space without displacing the
        # recent history selected above.
        additional_system_indices = [
            index
            for index in system_indices
            if index not in required_indices
        ]

        for index in additional_system_indices:

            message_tokens = self._message_tokens(
                messages[index]
            )

            if used_tokens + message_tokens <= self.max_tokens:

                selected_indices.add(index)
                processed_indices.add(index)

                used_tokens += message_tokens

        # --------------------------------------------------
        # 5. Consider other optional message types.
        # --------------------------------------------------

        for index in range(history_end - 1, -1, -1):

            if index in processed_indices:
                continue

            message = messages[index]

            if message.get("role") in (
                "user",
                "assistant",
                "system"
            ):
                continue

            message_tokens = self._message_tokens(message)

            if used_tokens + message_tokens <= self.max_tokens:

                selected_indices.add(index)
                processed_indices.add(index)

                used_tokens += message_tokens

        # --------------------------------------------------
        # 6. Restore chronological order.
        # --------------------------------------------------

        return [
            messages[index]
            for index in sorted(selected_indices)
        ]
