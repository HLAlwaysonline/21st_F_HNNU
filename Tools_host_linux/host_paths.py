"""Host file locations; Linux keeps the user's existing directories."""
import os
import sys
from pathlib import Path


def data_directory(*parts):
    root = (Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "2K301VisionHost"
            if sys.platform == "win32" else Path("/home/hl/05_AI/01_codex/03_Data"))
    return root.joinpath(*parts)


def recording_directory():
    return (Path.home() / "Videos" / "2K301VisionHost" if sys.platform == "win32"
            else Path("/home/hl/图片/智能车/视频录像"))
