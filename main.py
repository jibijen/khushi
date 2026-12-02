import sys

from config import POLICY_TEXT, REQUESTS
from knowledge import make_llm, make_embedder, chunk_policy, build_index

# CHANGE FOR SECOND:
# First question:  LeaveDesk
# Second question: WorkshopDesk
from tools import WorkshopDesk

# CHANGE FOR SECOND:
# First question:  ActionAgent
# Second question: WorkshopAgent
from agents import PolicyAgent, WorkshopAgent, Coordinator, summarize


def print_result(result):
    print()
    print(f"Request: {result['request']}")

    # CHANGE FOR SECOND:
    # First:
    # print(f"[{result['agent']}] {result['status']}")
    #
    # Second mein service bhi print karna hai:
    print(
        f"[{result['agent']}] {result['status']} "
        f"(service: {result['service']})"
    )

    print(f"Answer: {result['answer']}")


if __name__ == "__main__":

    # --check mode
    # SAME - yahan koi major change nahi
    if "--check" in sys.argv:
        llm = make_llm()

        reply = llm.invoke(
            "Reply with exactly: OCI Generative AI is working."
        )

        print(reply.content)

        embedder = make_embedder()

        print(
            "Embedding size:",
            len(embedder.embed_query("hello"))
        )

        sys.exit(0)


    # Build index
    # SAME
    embedder = make_embedder()

    index = build_index(
        chunk_policy(POLICY_TEXT),
        embedder
    )

    print("Indexed chunks:", len(index))


    # CHANGE FOR SECOND:
    # First:
    # desk = LeaveDesk()
    #
    # Second:
    desk = WorkshopDesk()


    coordinator = Coordinator(
        PolicyAgent(
            make_llm(),
            embedder,
            index
        ),

        # CHANGE FOR SECOND:
        # First:
        # ActionAgent(make_llm(), desk)
        #
        # Second:
        WorkshopAgent(
            make_llm(),
            desk
        )
    )


    # --interactive mode
    if "--interactive" in sys.argv:

        while True:

            # CHANGE FOR SECOND:
            # First:
            # text = input("Leave request (or exit):")
            #
            # Second:
            text = input("Service request (or exit):")

            if text.strip().lower() in ("", "exit", "quit"):
                break

            result = coordinator.process(text)
            print_result(result)

        sys.exit(0)


    # Normal mode
    # SAME
    results = [
        coordinator.process(text)
        for text in REQUESTS
    ]

    for result in results:
        print_result(result)


    # Final output
    print()

    # SAME
    print("Summary:", summarize(results))


    # CHANGE FOR SECOND:
    # First:
    # print("Leaves:", desk.leaves)
    #
    # Second:
    print("Bookings:", desk.bookings)


    # NEW IN SECOND QUESTION:
    # Ye first question mein nahi tha
    print("Express slots left:", desk.slots["express"])


    # SAME
    print("A2A messages:", len(coordinator.log))
