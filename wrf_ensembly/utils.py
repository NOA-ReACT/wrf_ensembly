import itertools
import math
import os
import re
import secrets
import shutil
import string
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from wrf_ensembly.console import logger


def rm_tree(p: Path):
    """
    Removes a directory tree recursively.
    Only handles files, symbolic links, and directories.

    Args:
        p: Path to remove
    """

    if p.is_file() or p.is_symlink():
        p.unlink()
    else:
        for child in p.iterdir():
            rm_tree(child)
        p.rmdir()


def int_to_letter_numeral(i: int) -> str:
    """
    Converts the given integer to a letter numeral, This is used by WPS when ungribing files (e.g., GRIBFILE.AAB), ...

    The first file (1) would be A, the second would be B, and so on. After Z, the next file would be BA, then BB, and so on.
    """

    if i < 1 or i > 17576:
        raise ValueError("i must be between 1 and 704 (AAA and ZZZ)")

    letters = list(itertools.product(string.ascii_uppercase, repeat=3))[i - 1]

    return "".join(letters).rjust(3, "A")


def copy(src: Path, dest: Path, ensure_dest_parent_exists=True):
    """
    Copies the file from `src` to `dest` using `shutil.copy` and logs the operation.

    Args:
        src: Source file
        dest: Destination file.
        ensure_dest_parent_exists: Whether to create the parent directory of `dest` if it doesn't exist.
    """

    logger.debug(f"Copying {src} to {dest}")
    if ensure_dest_parent_exists:
        dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dest)


def copy_replace(src: Path, dest: Path):
    """Atomically stage a private copy, including over read-only destinations.

    Unlike copying into an existing file, replacement needs directory write
    access rather than destination write access. Symlinks are replaced rather
    than followed, protecting shared input files. Source permissions are retained.
    A failed copy leaves the previous destination unchanged.
    """
    src, dest = Path(src), Path(dest)
    if src.absolute() == dest.absolute():
        raise shutil.SameFileError(f"Source and destination are identical: {src}")
    logger.debug(f"Staging {src} to {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".copy-", dir=dest.parent) as directory:
        staged = Path(directory) / "input"
        shutil.copy(src, staged)
        staged.replace(dest)


def move(src: Path, dest: Path, ensure_dest_parent_exists=True):
    """
    Moves the file from `src` to `dest` using `shutil.move` and logs the operation.

    Args:
        src: Source file
        dest: Destination file.
        ensure_dest_parent_exists: Whether to create the parent directory of `dest` if it doesn't exist.
    """

    logger.debug(f"Moving {src} to {dest}")
    if ensure_dest_parent_exists:
        dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(src, dest)


@contextmanager
def atomic_binary_open(path: Path, mode="wb"):
    """
    Opens a file in atomic mode, which means that the file is first opened in a temporary
    location and then moved to the final location after the file is closed.

    This function will attempt to create the temp file in the same directory but with a
    random prefix. So the process/user must have the appropriate permissions to create
    files in the same directory.

    Args:
        path: Path to the file
        mode: Mode to open the file in, default 'wb'
    """

    # Create a temp file
    tmp_file = path.parent / (path.name + ".tmp")
    with open(tmp_file, mode) as f:
        yield f

    # If the target exists, remove it
    if path.exists():
        path.unlink()

    # Move the temp file to the target location
    tmp_file.rename(path)


def atomic_write_text(path: Path, content: str):
    """
    Writes text to a file atomically: readers always see either the old file or the new
    one, never a partial write. Works without any locking, which makes it safe on network
    filesystems where fcntl-based locking is unreliable (NFS) or slow.

    The temporary file is created in the same directory as the target (rename is only
    atomic within a filesystem) with a name unique to this process, so several processes
    can write different files in the same directory concurrently.

    Args:
        path: Path to the file
        content: Text to write
    """

    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_file = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp_file, "w") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_file, path)
    except BaseException:
        tmp_file.unlink(missing_ok=True)
        raise


def filter_none_from_dict(dict: dict) -> dict:
    """
    Returns a new dictionary that does not contain any keys with a value of None.

    Args:
        dict: Dictionary to filter
    """

    return {k: v for k, v in dict.items() if v is not None}


def seconds_to_pretty_hours(seconds: int | float) -> str:
    """
    Converts seconds to hours minutes in the `HHh MMm` format
    """

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60

    return f"{hours:.0f}h {minutes:02.0f}m"


def parse_slurm_time(value: str) -> int:
    """
    Parses a SLURM time string (`--time`) into seconds. Accepts the formats sbatch does:
    `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM` and `D-HH:MM:SS`.
    """

    match = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d+))?(?::(\d+))?", value.strip())
    if match is None:
        raise ValueError(f"Invalid SLURM time {value!r}")
    days, a, b, c = match.groups()
    a = int(a)
    if days is not None:
        # D-HH, D-HH:MM, D-HH:MM:SS
        hours, minutes, seconds = a, int(b or 0), int(c or 0)
        return ((int(days) * 24 + hours) * 60 + minutes) * 60 + seconds
    if c is not None:
        return (a * 60 + int(b)) * 60 + int(c)  # HH:MM:SS
    if b is not None:
        return a * 60 + int(b)  # MM:SS
    return a * 60  # MM


def format_slurm_time(seconds: int | float) -> str:
    """Formats seconds as a SLURM time string, `D-HH:MM:SS`, rounding up to the minute"""

    minutes = math.ceil(seconds / 60)
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    return f"{days}-{hours:02d}:{minutes:02d}:00"


def bool_to_console_str(b: bool):
    """
    Converts a boolean to a string that can be printed to the console.
    """

    return "✅" if b else "❌"


class LockFile:
    """
    A simple lock file that can be used to prevent multiple processes from running the same code at the same time. It is implemented by creating a second file with the .lock suffix.

    Args:
        path: Path to the lock file
    """

    path: Path
    """The file to lock"""

    lockfile: Path
    """Path to the lockfile (.lock)"""

    timeout: int
    """Max amount of seconds to wait for a lockfile to clear"""

    pooling_interval = 5
    """How often to pool an existing lockfile"""

    def __init__(self, path: Path, timeout=10 * 60):
        self.path = path
        self.lockfile = path.with_suffix(".lock")
        self.timeout = timeout

    def __enter__(self):
        waiting_for = 0

        pooling = True
        while pooling:
            if self.lockfile.exists():
                logger.debug(f"Waiting for lockfile to be removed: {self.lockfile}")
                time.sleep(self.pooling_interval)
                waiting_for += self.pooling_interval
            else:
                try:
                    logger.debug(f"Creating lockfile: {self.lockfile}")
                    self.lockfile.touch(exist_ok=False)
                    pooling = False
                except FileExistsError:
                    logger.debug(
                        f"Lockfile was created by another process: {self.lockfile}"
                    )
                    time.sleep(self.pooling_interval)
                    waiting_for += self.pooling_interval

            if waiting_for > self.timeout:
                raise TimeoutError(
                    f"Lockfile was not removed after {self.timeout} seconds: {self.lockfile}"
                )

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger.debug(f"Releasing lockfile: {self.lockfile}")

        if exc_val is not None:
            logger.error(f"An exception occurred: {exc_val}")
        if self.lockfile.is_file():
            logger.debug(f"Removing lockfile: {self.lockfile}")
            self.lockfile.unlink(missing_ok=True)


def determine_jobs(job_param: Optional[int]) -> int:
    """
    Returns how many jobs you should run in parallel. It is determined by:
    - If `job_param` is not None and a positive number, it is returned.
    - If `job_param` is None, then SLURM_NTASKS is used from the environment if it exists.
    - If `job_param` is None and SLURM_NTASKS is not set, then 1 is returned and a warning is logged.

    Args:
        job_param: Number of jobs to run in parallel

    Returns:
        Number of jobs to run in parallel
    """
    if job_param is not None and job_param > 0:
        return job_param

    slurm_ntasks = os.getenv("SLURM_NTASKS")
    if slurm_ntasks is not None:
        try:
            return int(slurm_ntasks)
        except ValueError:
            logger.warning(f"Invalid SLURM_NTASKS value: {slurm_ntasks}")

    logger.warning(
        "job_param is None and SLURM_NTASKS is not set. Defaulting to 1 job."
    )
    return 1


def zip_files(filelist: list[Path], output: Path):
    """
    Puts all files from `filelist` into a zip archive at `output`.
    """

    with zipfile.ZipFile(output, "w") as zipf:
        for file in filelist:
            zipf.write(file, file.name)
