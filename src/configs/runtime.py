import os
from configparser import ConfigParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_config():
    config = ConfigParser(interpolation=None)
    with (PROJECT_ROOT / "configs" / "config.conf").open(encoding="utf-8") as file:
        config.read_file(file)
    return config


def get_rtsp_url():
    url = os.getenv("RTSP_URL")
    env_path = PROJECT_ROOT / ".env"
    if url is not None or not env_path.is_file():
        return url

    from dotenv import dotenv_values

    return dotenv_values(env_path, interpolate=False).get("RTSP_URL")
