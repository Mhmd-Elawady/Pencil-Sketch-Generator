"""
Pencil Sketch Generator - entry point.

    python main.py                       start the desktop application
    python main.py --overview [IMAGE]    show all processing steps in a Matplotlib figure
"""

import argparse
import os
import sys

# Make "src" importable even when the script is started from another folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    parser = argparse.ArgumentParser(description="Pencil Sketch Generator")
    parser.add_argument("--overview", nargs="?", const="images/input.jpg", metavar="IMAGE",
                        help="show a Matplotlib overview of every step instead of the GUI "
                             "(default image: images/input.jpg)")
    args = parser.parse_args()

    if args.overview:
        from src.image_processor import SketchError
        from src.overview import show_overview
        try:
            show_overview(args.overview)
        except SketchError as exc:
            sys.exit(f"Error: {exc}")
        return

    import tkinter as tk
    from src.gui import PencilSketchApp
    root = tk.Tk()
    PencilSketchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()