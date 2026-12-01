import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from tools.record_rtsp_video import record_video


class RecordRTSPVideoTests(unittest.TestCase):

    @patch("tools.record_rtsp_video.subprocess.run")
    def test_records_60_seconds_at_requested_fps(self, run):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "recording.mp4"

            def create_output(command, **kwargs):
                Path(command[-1]).write_bytes(b"video")
                return CompletedProcess(command, 0, "", "")

            run.side_effect = create_output

            result = record_video(
                rtsp_url="rtsp://camera/stream",
                duration=60,
                output_path=output_path,
                fps=5
            )

        command = run.call_args.args[0]
        self.assertEqual(result, output_path)
        self.assertEqual(command[command.index("-t") + 1], "60")
        self.assertEqual(command[command.index("-vf") + 1], "fps=5")
        self.assertEqual(command[command.index("-c:v") + 1], "libx264")


if __name__ == "__main__":
    unittest.main()
