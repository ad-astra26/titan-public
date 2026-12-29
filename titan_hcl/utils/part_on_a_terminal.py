"""The maker's part of the key is shown and typed on a terminal. What stands there is copied along when somebody
copies the screen, so no row stays there longer than it is needed.
"""
import shutil
import sys


def ask_and_wipe(question: str) -> str:
    """Asks, and takes the typed row off the screen again. The maker sees it while typing, to compare it with the
    paper.
    """
    row = input(question)
    lines = (len(question) + len(row)) // max(shutil.get_terminal_size().columns, 1) + 1
    sys.stdout.write(f"\x1b[{lines}A\r\x1b[J{question}(taken, and off the screen)\n")
    sys.stdout.flush()
    return row


def wipe_the_screen() -> None:
    """The screen and what was scrolled away."""
    sys.stdout.write("\x1b[H\x1b[2J\x1b[3J")
    sys.stdout.flush()
