from src.configs.settings import Settings
from src.pipeline.pipeline_manager import PipelineManager


def main():

    settings = Settings()

    pipeline = PipelineManager(settings)

    pipeline.start()


if __name__ == "__main__":

    main()
