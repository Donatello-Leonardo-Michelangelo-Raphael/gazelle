"""Entry point: ``python -m eyetracker``.

The NVIDIA engine runs in a spawned child process, which re-imports this module as
``__mp_main__``; keeping everything inside the guard means the child doesn't load the Qt app.
"""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from eyetracker.app import main
    raise SystemExit(main())
