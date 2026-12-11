import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


CLI_PATH = Path(__file__).resolve().parents[1] / "inference" / "cli_demo.py"


class InferenceCLITest(unittest.TestCase):
    def test_video_to_video_uses_input_frames(self):
        input_frames = [object()]
        output_frames = [object()]

        def generate(
            *,
            video,
            height,
            width,
            prompt,
            num_videos_per_prompt,
            num_inference_steps,
            use_dynamic_cfg,
            guidance_scale,
            generator,
        ):
            self.assertIs(video, input_frames)
            return SimpleNamespace(frames=[output_frames])

        pipe = MagicMock(side_effect=generate)
        diffusers = MagicMock()
        diffusers.CogVideoXVideoToVideoPipeline.from_pretrained.return_value = pipe
        diffusers.utils.load_video.return_value = input_frames
        argv = [
            str(CLI_PATH),
            "--prompt",
            "a garden",
            "--model_path",
            "THUDM/CogVideoX-5B",
            "--generate_type",
            "v2v",
            "--image_or_video_path",
            "input.mp4",
            "--num_frames",
            "49",
        ]
        modules = {"torch": MagicMock(), "diffusers": diffusers, "diffusers.utils": diffusers.utils}
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv):
            runpy.run_path(str(CLI_PATH), run_name="__main__")

        diffusers.utils.load_video.assert_called_once_with("input.mp4")
        diffusers.utils.export_to_video.assert_called_once_with(
            output_frames, "./output.mp4", fps=16
        )
