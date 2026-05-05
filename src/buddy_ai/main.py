#!/usr/bin/env python
import sys
import warnings
from buddy_ai.crew import BuddyAi

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

def run():
    query_str = sys.argv[2] if len(sys.argv) > 2 else "infection symptoms"
    inputs = {"query": query_str}

    crew_instance = BuddyAi()
    crew_instance.set_inputs(inputs)
    crew_instance.crew().kickoff(inputs=inputs)

def train():
    if len(sys.argv) < 4:
        print("Usage: python main.py train <n_iterations> <filename>")
        return

    inputs = {"query": "infection symptoms"}
    try:
        crew_instance = BuddyAi()
        crew_instance.set_inputs(inputs)
        crew_instance.crew().train(
            n_iterations=int(sys.argv[2]),
            filename=sys.argv[3],
            inputs=inputs
        )
    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

def replay():
    """
    Replay the crew execution from a specific task ID.
    Usage: python main.py replay <task_id>
    """
    if len(sys.argv) < 3:
        print("Usage: python main.py replay <task_id>")
        return

    try:
        BuddyAi().crew().replay(task_id=sys.argv[2])
    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

def test():
    if len(sys.argv) < 4:
        print("Usage: python main.py test <n_iterations> <eval_llm>")
        return

    inputs = {"query": "infection symptoms"}
    try:
        crew_instance = BuddyAi()
        crew_instance.set_inputs(inputs)
        crew_instance.crew().test(
            n_iterations=int(sys.argv[2]),
            eval_llm=sys.argv[3],
            inputs=inputs
        )
    except Exception as e:
        raise Exception(f"An error occurred while testing the crew: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <command> [args...]")
    else:
        command = sys.argv[1]
        if command == "run":
            run()
        elif command == "train":
            train()
        elif command == "replay":
            replay()
        elif command == "test":
            test()
        else:
            print(f"Unknown command: {command}")