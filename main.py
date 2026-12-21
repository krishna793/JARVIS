
from core.agent import JarvisAgent


def main():

    # Create the JARVIS agent
    jarvis = JarvisAgent()

    print("\n================================")
    print("       J.A.R.V.I.S v0.2")
    print("================================")
    print("All systems operational.")
    print("Good evening, sir.")
    print("How may I assist you today?")
    print("Type 'exit' to shut down.\n")

    while True:

        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit"]:
            print("\nJARVIS: Until next time, sir.")
            break

        if not user_input:
            continue

        try:
            print("\nJARVIS: ", end="", flush=True)

            for chunk in jarvis.process_message_stream(user_input):
                print(chunk, end="", flush=True)

            print("\n")

        except Exception as error:
            print(f"\nJARVIS encountered an error: {error}\n")


if __name__ == "__main__":
    main()
