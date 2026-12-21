
from services.performance_tracker import PerformanceTracker


def main():

    tracker = PerformanceTracker()

    tracker.display_history(limit=10)


if __name__ == "__main__":
    main()
