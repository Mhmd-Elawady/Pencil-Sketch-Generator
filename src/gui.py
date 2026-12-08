"""
gui.py
------
Tkinter desktop interface. It only handles windows, buttons and events;
every image operation is delegated to image_processor / sketch_generator.
"""

import base64
import os
import queue
import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, font as tkfont, messagebox, ttk

import cv2

from . import image_processor as ip
from . import sketch_generator as sg

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(PROJECT_DIR, "images")
OUTPUTS_DIR = os.path.join(PROJECT_DIR, "outputs")

# ---- Dark theme with green accent ----
BG, PANEL, TROUGH = "#121212", "#1E1E1E", "#333333"
FG, MUTED = "#E8E8E8", "#9A9A9A"
ACCENT, ACCENT_HOVER, ERROR = "#00C853", "#00E676", "#FF5252"

# key, label, minimum, maximum, odd values only?
SLIDERS = [
    ("blur_ksize", "Gaussian blur kernel", ip.MIN_KERNEL, ip.MAX_KERNEL, True),
    ("canny_low", "Canny minimum threshold", 0, 254, False),
    ("canny_high", "Canny maximum threshold", 1, 255, False),
    ("sketch_ksize", "Sketch smoothing kernel", ip.MIN_KERNEL, ip.MAX_KERNEL, True),
    ("intensity", "Sketch intensity", 0, 100, False),
]

# Tab title, result key, short explanation (useful for the presentation)
TABS = [
    ("Grayscale", "gray",
     "Grayscale (cv2.cvtColor): keeps only brightness. Edges and shading depend on brightness alone."),
    ("Gaussian Blur", "blurred",
     "Gaussian Blur (cv2.GaussianBlur): weighted average of neighbours. Removes noise before edge detection."),
    ("Sobel X", "sobel_x",
     "Sobel X (cv2.Sobel, dx=1): horizontal brightness change. Highlights vertical edges."),
    ("Sobel Y", "sobel_y",
     "Sobel Y (cv2.Sobel, dy=1): vertical brightness change. Highlights horizontal edges."),
    ("Combined Sobel", "sobel_combined",
     "Combined Sobel: gradient magnitude sqrt(Gx² + Gy²). Edges in every direction."),
    ("Canny Edge Detection", "canny",
     "Canny (cv2.Canny): thin edges chosen with a minimum and a maximum threshold. Adjust both sliders."),
]


class ImagePanel(tk.Frame):
    """Shows a NumPy image scaled to fit the available space (keeps aspect ratio)."""

    def __init__(self, master, title=None, font=None):
        super().__init__(master, bg=PANEL)
        if title:
            tk.Label(self, text=title, bg=PANEL, fg=FG, font=font).pack(anchor="w", padx=12, pady=(8, 0))
        # The holder has a fixed requested size; the label is placed inside it, so a large
        # picture can never force the window to grow.
        self.holder = tk.Frame(self, bg=PANEL, width=40, height=40)
        self.holder.pack(fill="both", expand=True, padx=8, pady=8)
        self.view = tk.Label(self.holder, text="No image", bg=PANEL, fg=MUTED)
        self.view.place(relx=0, rely=0, relwidth=1, relheight=1)
        self._array = None
        self._photo = None
        self._key = None
        self._after = None
        self.holder.bind("<Configure>", self._on_configure)

    def set_image(self, array):
        """Show a BGR or grayscale uint8 array (or None to clear the panel)."""
        self._array = array
        self._key = None
        if array is None:
            self._photo = None
            self.view.configure(image="", text="No image")
        else:
            self.refresh()

    def _on_configure(self, _event):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(40, self.refresh)    # wait until resizing stops

    def refresh(self):
        self._after = None
        if self._array is None or not self.winfo_ismapped():   # hidden tabs are skipped
            return
        width, height = self.holder.winfo_width(), self.holder.winfo_height()
        if width < 20 or height < 20:
            return
        key = (id(self._array), width, height)
        if key == self._key:
            return
        self._key = key
        img_h, img_w = self._array.shape[:2]
        scale = min(width / img_w, height / img_h)
        size = (max(1, int(img_w * scale)), max(1, int(img_h * scale)))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        small = cv2.resize(self._array, size, interpolation=interpolation)
        # Tk can display PNG data directly, so no extra imaging library is needed
        ok, buffer = cv2.imencode(".png", small, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if ok:
            self._photo = tk.PhotoImage(data=base64.b64encode(buffer.tobytes()))
            self.view.configure(image=self._photo, text="")


class PencilSketchApp:
    def __init__(self, root):
        self.root = root
        self.original = None          # full-size BGR image
        self.working = None           # smaller copy used for live previews
        self.scale = 1.0              # working size / original size
        self.image_path = None
        self.results = None           # dict returned by sg.run_pipeline
        self.results_params = None    # parameters that produced self.results
        self.auto_update = False      # re-run automatically when a slider moves
        self._updating = False
        self._after_id = None
        self._latest = {}             # newest job number per kind ("generate", "save")
        self._queue = queue.Queue()
        self.sliders = {}
        self.tab_panels = {}

        root.title("Pencil Sketch Generator")
        root.geometry("1280x800")
        root.minsize(1050, 680)
        root.configure(bg=BG)
        root.report_callback_exception = self._on_unexpected_error

        self._setup_fonts_and_style()
        self._build_sidebar()
        self._build_main_area()
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # Interface construction
    # ------------------------------------------------------------------
    def _setup_fonts_and_style(self):
        available = set(tkfont.families())
        family = next((f for f in ("Segoe UI", "Helvetica Neue", "Inter", "DejaVu Sans", "Arial")
                       if f in available), "Helvetica")
        self.font_title = (family, 18, "bold")
        self.font_head = (family, 11, "bold")
        self.font_body = (family, 10)
        self.font_small = (family, 9)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TButton", font=self.font_body, padding=(10, 8), background="#2C2C2C",
                        foreground=FG, borderwidth=0, focusthickness=0)
        style.map("TButton", background=[("active", "#3A3A3A")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#001B0A",
                        font=(family, 10, "bold"))
        style.map("Accent.TButton", background=[("active", ACCENT_HOVER)])
        style.configure("TNotebook", background=BG, borderwidth=0, bordercolor=PANEL,
                        lightcolor=PANEL, darkcolor=PANEL)
        style.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(14, 7),
                        font=self.font_body, borderwidth=0, bordercolor=PANEL,
                        lightcolor=PANEL, darkcolor=PANEL)
        style.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#001B0A")],
                  lightcolor=[("selected", ACCENT)], darkcolor=[("selected", ACCENT)],
                  bordercolor=[("selected", ACCENT)])
        style.configure("Accent.Horizontal.TScale", background=ACCENT, troughcolor=TROUGH,
                        bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT)

    def _build_sidebar(self):
        side = tk.Frame(self.root, bg=PANEL, width=300)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        tk.Label(side, text="Pencil Sketch\nGenerator", bg=PANEL, fg=ACCENT, font=self.font_title,
                 justify="left").pack(anchor="w", padx=20, pady=(22, 4))
        tk.Label(side, text="Turn a photo into a realistic pencil drawing using grayscale, "
                            "Gaussian blur, Sobel and Canny edge detection.",
                 bg=PANEL, fg=MUTED, font=self.font_small, justify="left",
                 wraplength=260).pack(anchor="w", padx=20, pady=(0, 14))

        for text, command, style in (("Upload Image", self.upload_image, "TButton"),
                                     ("Generate Sketch", self.generate, "Accent.TButton"),
                                     ("Reset", self.reset, "TButton"),
                                     ("Save Result", self.save_result, "TButton")):
            ttk.Button(side, text=text, command=command, style=style,
                       cursor="hand2").pack(fill="x", padx=20, pady=4)

        tk.Frame(side, bg=TROUGH, height=1).pack(fill="x", padx=20, pady=(14, 6))
        tk.Label(side, text="Processing controls", bg=PANEL, fg=FG,
                 font=self.font_head).pack(anchor="w", padx=20, pady=(0, 2))

        defaults = ip.SketchParams()
        for key, label, low, high, odd in SLIDERS:
            row = tk.Frame(side, bg=PANEL)
            row.pack(fill="x", padx=20, pady=(6, 0))
            text = tk.Label(row, bg=PANEL, fg=FG, font=self.font_small, anchor="w")
            text.pack(fill="x")
            scale = ttk.Scale(row, from_=low, to=high, orient="horizontal",
                              style="Accent.Horizontal.TScale",
                              command=lambda raw, k=key: self._on_slider(k, raw))
            scale.pack(fill="x", pady=(2, 0))
            self.sliders[key] = (scale, text, label, low, odd)
            self._set_slider(key, getattr(defaults, key))

    def _build_main_area(self):
        main = tk.Frame(self.root, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=(10, 10), pady=10)
        main.rowconfigure(0, weight=3)
        main.rowconfigure(1, weight=2)
        main.columnconfigure(0, weight=1, uniform="previews")
        main.columnconfigure(1, weight=1, uniform="previews")

        self.original_panel = ImagePanel(main, "Original Image", self.font_head)
        self.original_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5), pady=(0, 8))
        self.sketch_panel = ImagePanel(main, "Final Pencil Sketch", self.font_head)
        self.sketch_panel.grid(row=0, column=1, sticky="nsew", padx=(5, 0), pady=(0, 8))

        self.notebook = ttk.Notebook(main)
        self.notebook.grid(row=1, column=0, columnspan=2, sticky="nsew")
        for title, key, description in TABS:
            tab = tk.Frame(self.notebook, bg=PANEL)
            tk.Label(tab, text=description, bg=PANEL, fg=MUTED, font=self.font_small,
                     anchor="w").pack(fill="x", padx=12, pady=(8, 0))
            panel = ImagePanel(tab)
            panel.pack(fill="both", expand=True)
            self.tab_panels[key] = panel
            self.notebook.add(tab, text=title)
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self.root.after(30, self._refresh_panels))

        self.status = tk.Label(main, text="Upload an image to begin.", bg=PANEL, fg=MUTED,
                               font=self.font_small, anchor="w", padx=12, pady=6)
        self.status.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))

    def _refresh_panels(self):
        self.original_panel.refresh()
        self.sketch_panel.refresh()
        for panel in self.tab_panels.values():
            panel.refresh()

    def _set_status(self, text, error=False):
        self.status.configure(text=text, fg=ERROR if error else MUTED)

    # ------------------------------------------------------------------
    # Sliders
    # ------------------------------------------------------------------
    def _set_slider(self, key, value):
        scale, text, label, _low, _odd = self.sliders[key]
        self._updating = True
        try:
            scale.set(value)
        finally:
            self._updating = False
        text.configure(text=f"{label}: {value}")

    def _on_slider(self, key, raw):
        if self._updating:
            return
        _scale, _text, _label, low, odd = self.sliders[key]
        value = low + 2 * int(round((float(raw) - low) / 2)) if odd else int(round(float(raw)))
        self._set_slider(key, value)             # snaps odd-only sliders and updates the label
        if self.auto_update:                     # wait until the user stops moving the slider
            if self._after_id:
                self.root.after_cancel(self._after_id)
            self._after_id = self.root.after(250, lambda: self.generate(dialog=False))

    def _read_params(self):
        values = {key: int(round(float(self.sliders[key][0].get()))) for key in self.sliders}
        return ip.SketchParams(**values)

    # ------------------------------------------------------------------
    # Button actions
    # ------------------------------------------------------------------
    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select an image", initialdir=IMAGES_DIR if os.path.isdir(IMAGES_DIR) else None,
            filetypes=[("Images", "*.jpg *.jpeg *.png"), ("All files", "*.*")])
        if path:                                 # empty string = dialog cancelled
            self.load_path(path)

    def load_path(self, path):
        """Load an image file and show it as the original."""
        try:
            image = ip.load_image(path)
        except ip.SketchError as exc:
            self._report_error(exc)
            return
        self.original = image
        self.working, self.scale = ip.make_working_copy(image)
        self.image_path = path
        self._clear_results()
        self.original_panel.set_image(self.working)
        height, width = image.shape[:2]
        self._set_status(f"Loaded {os.path.basename(path)} ({width}x{height}). Click 'Generate Sketch'.")

    def generate(self, dialog=True):
        """Run every processing step on the working copy (in a background thread)."""
        if self.working is None:
            self._report_error(ip.SketchError("No image selected. Click 'Upload Image' first."), dialog)
            return
        try:
            params = self._read_params()
            params.validate()
        except ip.SketchError as exc:
            self._report_error(exc, dialog)
            return
        self.auto_update = True
        working = self.working

        def work():
            return params, sg.run_pipeline(working, params)

        self._run_in_background("generate", work, self._show_results, "Processing...", dialog)

    def reset(self):
        """Restore default settings and clear all results (the loaded image is kept)."""
        if self._after_id:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self._clear_results()
        defaults = ip.SketchParams()
        for key in self.sliders:
            self._set_slider(key, getattr(defaults, key))
        self._set_status("Settings reset." if self.working is None
                         else "Settings reset. Click 'Generate Sketch' to process again.")

    def save_result(self):
        """Ask for a file name and save the sketch at the ORIGINAL image resolution."""
        if self.results is None:
            self._report_error(ip.SketchError("Nothing to save yet. Generate a sketch first."))
            return
        stem = os.path.splitext(os.path.basename(self.image_path or "image"))[0]
        path = filedialog.asksaveasfilename(
            title="Save sketch", defaultextension=".png", initialfile=f"{stem}_sketch.png",
            initialdir=OUTPUTS_DIR if os.path.isdir(OUTPUTS_DIR) else None,
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg *.jpeg")])
        if not path:
            return
        original, scale, params = self.original, self.scale, self.results_params

        def work():
            ip.save_image(path, sg.full_resolution_sketch(original, params, scale))
            return path

        self._run_in_background("save", work, lambda p: self._set_status(f"Saved: {p}"),
                                "Saving...", True)

    # ------------------------------------------------------------------
    # Results and background processing
    # ------------------------------------------------------------------
    def _clear_results(self):
        self._latest["generate"] = self._latest.get("generate", 0) + 1   # ignore jobs still running
        self.results = self.results_params = None
        self.auto_update = False
        self.sketch_panel.set_image(None)
        for panel in self.tab_panels.values():
            panel.set_image(None)

    def _show_results(self, outcome):
        self.results_params, self.results = outcome
        self.sketch_panel.set_image(self.results["sketch"])
        for key, panel in self.tab_panels.items():
            panel.set_image(self.results[key])
        self._set_status("Done. Move a slider to update the results.")

    def _run_in_background(self, kind, work, on_success, message, dialog):
        """Run work() in a thread so the window stays responsive.
        Only the newest job of each kind is used; older results are discarded."""
        number = self._latest.get(kind, 0) + 1
        self._latest[kind] = number
        self._set_status(message)

        def target():
            try:
                result = work()
            except Exception as exc:             # reported in the GUI thread
                result = exc
            self._queue.put((kind, number, on_success, dialog, result))

        threading.Thread(target=target, daemon=True).start()

    def _poll_queue(self):
        """Runs every 50 ms in the GUI thread and collects finished jobs."""
        try:
            while True:
                kind, number, on_success, dialog, result = self._queue.get_nowait()
                if number != self._latest.get(kind):
                    continue                     # outdated result
                if isinstance(result, Exception):
                    self._report_error(result, dialog)
                else:
                    on_success(result)
        except queue.Empty:
            pass
        self.root.after(50, self._poll_queue)

    # ------------------------------------------------------------------
    # Error reporting
    # ------------------------------------------------------------------
    def _report_error(self, exc, dialog=True):
        """Show an understandable message instead of crashing."""
        if isinstance(exc, ip.SketchError):
            message = str(exc)
        else:
            traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
            message = f"Unexpected error: {exc}"
        self._set_status(message.replace("\n", " "), error=True)
        if dialog:
            messagebox.showerror("Pencil Sketch Generator", message)

    def _on_unexpected_error(self, _exc_type, exc, _tb):
        self._report_error(exc)