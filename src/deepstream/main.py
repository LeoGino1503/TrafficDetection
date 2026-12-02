from src.deepstream.pipeline import DeepStreamPipeline


def main():

    print("=" * 50)
    print("Traffic Detection - DeepStream 6.4")
    print("=" * 50)

    app = DeepStreamPipeline()

    app.run()


if __name__ == "__main__":
    main()
