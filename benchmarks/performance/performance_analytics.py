from services.performance_tracker import PerformanceTracker


def main():

    tracker = PerformanceTracker()

    tracker.display_statistics()


if __name__ == "__main__":
    main()