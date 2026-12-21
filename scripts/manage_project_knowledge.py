"""
JARVIS Project Knowledge Manager
Run from the JARVIS project root:
    .\.venv\Scripts\python.exe -m scripts.manage_project_knowledge

This interface uses ProjectKnowledgeManager; it does not access SQLite directly.
"""

from memory.project_knowledge_manager import ProjectKnowledgeManager


def pause():
    input("\nPress Enter to continue...")


def read_required(prompt):
    while True:
        value = input(prompt).strip()
        if value:
            return value
        print("This field cannot be empty.")


def display_facts(facts):
    if not facts:
        print("\nNo project knowledge facts found.")
        return

    print(f"\nFound {len(facts)} fact(s)\n")
    print("=" * 88)

    for index, fact in enumerate(facts, start=1):
        status = "VERIFIED" if fact.get("verified") else "UNVERIFIED"
        print(f"{index}. [{status}] {fact.get('key', '')}")
        print(f"   Category : {fact.get('category', '')}")
        print(f"   Value    : {fact.get('value', '')}")
        print(f"   Source   : {fact.get('source', '')}")
        print("-" * 88)


def list_facts(manager):
    print("\n1. All facts")
    print("2. Verified facts only")
    print("3. Unverified facts only")
    choice = input("Choose a filter: ").strip()

    if choice == "1":
        facts = manager.get_all_facts(verified_only=False)
    elif choice == "2":
        facts = manager.get_all_facts(verified_only=True)
    elif choice == "3":
        facts = [
            fact for fact in manager.get_all_facts(verified_only=False)
            if not fact.get("verified")
        ]
    else:
        print("Invalid choice.")
        return

    display_facts(facts)


def add_or_update_fact(manager):
    print("\nADD / UPDATE PROJECT FACT")
    print("If the key already exists, its record will be updated.")

    category = read_required("Category (e.g. llm, database, architecture): ")
    key = read_required("Unique key (e.g. llm.default_model): ")
    value = read_required("Fact value: ")
    source = read_required("Source / evidence: ")

    current = manager.get_fact(key)
    if current:
        print("\nAn existing fact with this key was found.")
        print(f"Current value: {current.get('value', '')}")
        print(f"Current verification: {current.get('verified', False)}")
        confirm = input("Update this fact? (y/n): ").strip().lower()
        if confirm != "y":
            print("Update cancelled.")
            return

        # Preserve its current verification state. A changed fact should
        # not silently remain verified; require a fresh verification.
        verified = False
    else:
        verified = False

    manager.add_fact(
        category=category,
        key=key,
        value=value,
        source=source,
        verified=verified
    )
    print("Fact saved as UNVERIFIED. Verify it after checking its evidence.")


def inspect_fact(manager):
    key = read_required("\nEnter the exact fact key: ")
    fact = manager.get_fact(key)

    if not fact:
        print("No fact found with that key.")
        return

    display_facts([fact])


def change_verification(manager, verified):
    key = read_required("\nEnter the exact fact key: ")
    fact = manager.get_fact(key)

    if not fact:
        print("No fact found with that key.")
        return

    if bool(fact.get("verified")) == verified:
        print("The fact already has that verification status.")
        return

    print(f"\nKey   : {fact.get('key', '')}")
    print(f"Value : {fact.get('value', '')}")
    action = "VERIFY" if verified else "MARK AS UNVERIFIED"
    confirm = input(f"Confirm {action}? (y/n): ").strip().lower()

    if confirm == "y":
        manager.set_verification(key, verified)
        print("Verification status updated.")
    else:
        print("Operation cancelled.")


def delete_fact(manager):
    key = read_required("\nEnter the exact fact key to delete: ")
    fact = manager.get_fact(key)

    if not fact:
        print("No fact found with that key.")
        return

    display_facts([fact])
    confirm = input(
        "\nThis permanently deletes the project fact. Type DELETE to confirm: "
    ).strip()

    if confirm == "DELETE":
        if manager.delete_fact(key):
            print("Fact deleted.")
        else:
            print("The fact could not be deleted or no longer exists.")
    else:
        print("Deletion cancelled.")


def main():
    manager = ProjectKnowledgeManager()

    actions = {
        "1": ("List project facts", lambda: list_facts(manager)),
        "2": ("Add or update a fact", lambda: add_or_update_fact(manager)),
        "3": ("Inspect one fact", lambda: inspect_fact(manager)),
        "4": ("Verify a fact", lambda: change_verification(manager, True)),
        "5": ("Mark a fact unverified", lambda: change_verification(manager, False)),
        "6": ("Delete a fact", lambda: delete_fact(manager)),
    }

    while True:
        print("\n" + "=" * 52)
        print("             JARVIS PROJECT KNOWLEDGE")
        print("=" * 52)
        for number, (label, _) in actions.items():
            print(f"{number}. {label}")
        print("0. Exit")

        choice = input("\nSelect an action: ").strip()

        if choice == "0":
            print("Exiting Project Knowledge Manager.")
            break

        action = actions.get(choice)
        if not action:
            print("Invalid choice. Select a listed number.")
            pause()
            continue

        try:
            action[1]()
        except Exception as error:
            print(f"\nOperation failed: {error}")
            print("No success is assumed; check the fact before retrying.")

        pause()


if __name__ == "__main__":
    main()
