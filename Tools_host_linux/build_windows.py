"""Run with Windows Python + requirements-windows.txt + PyInstaller installed."""
import argparse
from importlib import metadata
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description="构建 Windows x64 免安装上位机")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("需要 Windows 版 Python；不能用 Linux PyInstaller 生成 Windows 程序。")
    import PyInstaller.__main__
    source = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    PyInstaller.__main__.run([
        "--noconfirm", "--clean", "--onedir", "--windowed", "--noupx",
        "--name", "2K301VisionHost", "--paths", str(source),
        "--distpath", str(output / "dist"), "--workpath", str(output / "build"),
        "--specpath", str(output),
        "--add-data", str(source / "icon.svg") + ";.",
        "--add-data", str(source / "使用手册.md") + ";.",
        str(source / "windows_entry.py"),
    ])
    release = output / "dist" / "2K301VisionHost"
    shutil.copy2(source / "WINDOWS.md", release / "使用说明.txt")
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        (release / "licenses").mkdir(exist_ok=True)
        shutil.copy2(python_license, release / "licenses" / "PYTHON-LICENSE.txt")
    # Keep dependency licences and the editable host code with the portable folder.
    for package in ("PySide6-Essentials", "shiboken6", "numpy", "opencv-python-headless", "PyInstaller"):
        dist = metadata.distribution(package)
        for file in dist.files or []:
            if "license" in str(file).lower() or "copying" in str(file).lower():
                origin = Path(dist.locate_file(file))
                if origin.is_file():
                    target = release / "licenses" / str(file)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(origin, target)
    for file in source.iterdir():
        if file.suffix in (".py", ".md", ".txt", ".svg"):
            target = release / "source" / file.name
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(file, target)
    print(f"完成：{release}")


if __name__ == "__main__":
    main()
