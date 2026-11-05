"""Windows GUI entry point with a writable log for a console-free package."""
import faulthandler
import sys
import traceback

from host_paths import data_directory


def main():
    log_dir = data_directory("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "app.log"
    if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
        log_path.replace(log_dir / "app.previous.log")
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        faulthandler.enable(log)
        try:
            from app import main as start
            return start()
        except Exception:
            traceback.print_exc()
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"上位机启动失败，请查看日志：\n{log_path}", "2K301 上位机", 0x10)
            return 1
        finally:
            faulthandler.disable()
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


if __name__ == "__main__":
    raise SystemExit(main())
