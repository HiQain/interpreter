from .worker import MTWorker


if __name__ == "__main__":
    worker = MTWorker()
    worker.run()
