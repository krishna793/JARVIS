
from services.hardware_monitor import HardwareMonitor


def main():

    monitor = HardwareMonitor()

    monitor.display_report()


if __name__ == "__main__":
    main()
