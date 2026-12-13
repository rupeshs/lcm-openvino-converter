"""Simple GUI for lcm-convert.py: converts a Stable Diffusion model to an LCM OpenVINO model."""

import ctypes
import json
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

APP_DIR = Path(__file__).resolve().parent
CONVERT_SCRIPT = APP_DIR / "lcm-convert.py"
# pythonw.exe has no console output, so always run the script with python.exe
PYTHON = Path(sys.executable).with_name("python.exe")

SOURCE_FILE = "file"
SOURCE_FOLDER = "folder"
SOURCE_HUB = "hub"
SOURCES = {
    SOURCE_FILE: ("Model file", "A .safetensors file, for example from Civitai"),
    SOURCE_FOLDER: ("Model folder", "A diffusers folder that contains model_index.json"),
    SOURCE_HUB: ("Hugging Face", "A model id, for example Lykon/dreamshaper-7"),
}

TYPE_SD15 = "SD 1.5"
TYPE_SDXL = "SDXL"
TYPE_SSD1B = "SSD-1B"
TYPE_ARGS = {TYPE_SD15: [], TYPE_SDXL: ["--sdxl"], TYPE_SSD1B: ["--ssd-1b"]}

# The steps that lcm-convert.py prints
STEPS = ["Loading model", "Adding LCM LoRA", "Saving LCM model", "Converting to OpenVINO"]

NAME_SUFFIX = "-lcm-openvino"
MAX_LINES_PER_POLL = 500
TERMINAL_CODE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_BAR_LINE = re.compile(r"\d+%\|")
ERROR_LINE = re.compile(r"^[\w.]*(Error|Exception|Interrupt)\b.*")


def detect_model_type(source, model):
    """Returns SD 1.5 or SDXL, or None if unknown. SSD-1B is reported as SDXL."""
    try:
        if source == SOURCE_FILE:
            # A safetensors file starts with the header size followed by a JSON header
            with open(model, "rb") as file:
                (size,) = struct.unpack("<Q", file.read(8))
                if size > 100_000_000:
                    return None
                keys = json.loads(file.read(size))
            if any(key.startswith("conditioner.embedders.1.") for key in keys):
                return TYPE_SDXL
            if any(key.startswith("cond_stage_model.transformer.") for key in keys):
                return TYPE_SD15
        elif source == SOURCE_FOLDER:
            index = json.loads(Path(model, "model_index.json").read_text("utf-8"))
            is_sdxl = "XL" in index["_class_name"]
            return TYPE_SDXL if is_sdxl else TYPE_SD15
    except (OSError, ValueError, KeyError, struct.error):
        pass
    return None


def find_problem(source, model, name, save_in):
    """Returns a message for the user, or None if the conversion can start."""
    if not model:
        return "Choose a model to convert."
    if source == SOURCE_FILE:
        if not os.path.isfile(model):
            return f"Model file not found:\n{model}"
        if not model.lower().endswith(".safetensors"):
            return "The model file must be a .safetensors file."
    elif source == SOURCE_FOLDER:
        if not os.path.isfile(os.path.join(model, "model_index.json")):
            return "This is not a diffusers model folder, model_index.json is missing."
    elif not re.fullmatch(r"[\w.-]+/[\w.-]+", model):
        return "Enter the Hugging Face model id as owner/model,\nfor example Lykon/dreamshaper-7"
    if not name:
        return "Enter a name for the new model."
    if re.search(r'[<>:"/\\|?*]', name) or name.endswith("."):
        return 'The name can not contain < > : " / \\ | ? * or end with a dot.'
    if not os.path.isdir(save_in):
        return "Choose an existing folder to save the new model in."
    if os.path.exists(os.path.join(save_in, name)):
        return f'"{name}" already exists in this folder.\nEnter another name.'
    return None


class Conversion(threading.Thread):
    """Runs lcm-convert.py and reports ("line", text) and ("done", status, text) events.

    Everything is written to a temporary folder next to the result. The result is moved
    into place only when the conversion succeeds and the temporary folder is deleted.
    """

    def __init__(self, source, model, model_type, output, events):
        super().__init__(daemon=True)
        self.source = source
        self.model = model
        self.model_type = model_type
        self.output = Path(output)
        self.events = events
        self.process = None
        self.cancelled = False
        self.lock = threading.Lock()

    def command(self):
        command = [str(PYTHON), str(CONVERT_SCRIPT), "--name", "lcm", "--openvino", "ov"]
        command += ["--model", self.model] + TYPE_ARGS[self.model_type]
        if self.source == SOURCE_HUB:
            command.append("--huggingface")
        return command

    def cancel(self):
        self.cancelled = True
        # Stopping can take a few seconds, do not block the window
        threading.Thread(target=self.stop_process, daemon=True).start()

    def stop_process(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                # python.exe of an environment starts a child process, so stop the whole tree
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                    capture_output=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )

    def run(self):
        work_dir = None
        status, text = "failed", "See the details below."
        try:
            work_dir = tempfile.mkdtemp(prefix="lcm-convert-", dir=self.output.parent)
            error = self.run_script(work_dir)
            if self.cancelled:
                status, text = "cancelled", ""
            elif self.process.returncode != 0:
                text = error or text
            else:
                os.rename(os.path.join(work_dir, "ov"), self.output)
                status, text = "ok", ""
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
        finally:
            if work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)
                if os.path.exists(work_dir):
                    self.events.put(("line", f"Could not delete {work_dir}"))
            self.events.put(("done", status, text))

    def run_script(self, work_dir):
        env = dict(
            os.environ,
            PYTHONIOENCODING="utf-8",
            HF_HUB_DISABLE_SYMLINKS_WARNING="1",
        )
        with self.lock:
            if self.cancelled:
                return None
            self.process = subprocess.Popen(
                self.command(),
                cwd=work_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        error = None
        for line in self.process.stdout:
            line = TERMINAL_CODE.sub("", line).rstrip()
            # Progress bars write many empty lines
            if not line:
                continue
            if ERROR_LINE.match(line):
                error = line
            self.events.put(("line", line))
        self.process.wait()
        return error


class App(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=20)
        self.root = root
        self.events = queue.Queue()
        self.conversion = None
        self.auto_name = ""
        self.progress_line_shown = False

        self.source = tk.StringVar(value=SOURCE_FILE)
        self.model = tk.StringVar()
        self.model_type = tk.StringVar(value=TYPE_SD15)
        self.name = tk.StringVar()
        self.save_in = tk.StringVar(value=str(APP_DIR))
        self.hint = tk.StringVar()
        self.status = tk.StringVar(value="Choose a model to start.")

        self.inputs = []
        self.build()
        self.source_changed()
        self.model.trace_add("write", lambda *_: self.model_changed())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def build(self):
        self.root.title("LCM OpenVINO Converter")
        self.pack(fill="both", expand=True)
        self.columnconfigure(1, weight=1)
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 15))
        style.configure("Hint.TLabel", foreground="#5f5f5f")
        style.configure("Big.TButton", padding=(24, 6))

        ttk.Label(self, text="Convert a model to LCM OpenVINO", style="Title.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 16)
        )

        self.label(1, "Convert from")
        sources = ttk.Frame(self)
        sources.grid(row=1, column=1, columnspan=2, sticky="w", pady=4)
        for value, (text, _) in SOURCES.items():
            self.radio(sources, text, self.source, value, self.source_changed)

        self.label(2, "Model")
        self.model_entry = self.entry(2, self.model)
        self.browse_button = self.button(2, "Browse...", self.browse_model)
        ttk.Label(self, textvariable=self.hint, style="Hint.TLabel").grid(
            row=3, column=1, columnspan=2, sticky="w", pady=(0, 8)
        )

        self.label(4, "Model type")
        types = ttk.Frame(self)
        types.grid(row=4, column=1, columnspan=2, sticky="w", pady=4)
        for text in TYPE_ARGS:
            self.radio(types, text, self.model_type, text, self.suggest_name)

        self.label(5, "New model name")
        self.entry(5, self.name, columnspan=2)
        self.label(6, "Save in")
        self.entry(6, self.save_in)
        self.button(6, "Browse...", self.browse_save_in)

        actions = ttk.Frame(self)
        actions.grid(row=7, column=0, columnspan=3, sticky="ew", pady=(20, 12))
        self.convert_button = ttk.Button(
            actions, text="Convert", style="Big.TButton", command=self.convert
        )
        self.convert_button.pack(side="left")
        self.cancel_button = ttk.Button(
            actions, text="Cancel", style="Big.TButton", command=self.cancel, state="disabled"
        )
        self.cancel_button.pack(side="left", padx=8)
        self.open_button = ttk.Button(
            actions, text="Open folder", style="Big.TButton", command=self.open_result
        )

        self.progress = ttk.Progressbar(self, mode="indeterminate")
        self.progress.grid(row=8, column=0, columnspan=3, sticky="ew")
        # Shown only while converting, keep its space so that the window does not jump
        self.rowconfigure(8, minsize=self.progress.winfo_reqheight())
        self.progress.grid_remove()
        self.status_label = ttk.Label(self, textvariable=self.status, wraplength=560)
        self.status_label.grid(row=9, column=0, columnspan=3, sticky="w", pady=(8, 4))

        self.details_button = ttk.Button(self, text="Show details", command=self.toggle_details)
        self.details_button.grid(row=10, column=0, sticky="w", pady=(4, 0))
        self.details = ttk.Frame(self)
        scrollbar = ttk.Scrollbar(self.details)
        self.log = tk.Text(
            self.details,
            height=12,
            width=1,  # Use the width of the window
            wrap="word",
            state="disabled",
            font=("Consolas", 9),
            yscrollcommand=scrollbar.set,
        )
        scrollbar.configure(command=self.log.yview)
        scrollbar.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)
        self.rowconfigure(11, weight=1)

    def label(self, row, text):
        ttk.Label(self, text=text).grid(row=row, column=0, sticky="w", padx=(0, 16), pady=4)

    def entry(self, row, variable, columnspan=1):
        entry = ttk.Entry(self, textvariable=variable, width=62)
        entry.grid(row=row, column=1, columnspan=columnspan, sticky="ew", pady=4)
        self.inputs.append(entry)
        return entry

    def button(self, row, text, command):
        button = ttk.Button(self, text=text, command=command)
        button.grid(row=row, column=2, padx=(8, 0), pady=4)
        self.inputs.append(button)
        return button

    def radio(self, parent, text, variable, value, command=None):
        radio = ttk.Radiobutton(
            parent, text=text, variable=variable, value=value, command=command or (lambda: None)
        )
        radio.pack(side="left", padx=(0, 18))
        self.inputs.append(radio)

    # Form

    def source_changed(self):
        self.model.set("")
        self.hint.set(SOURCES[self.source.get()][1])
        if self.source.get() == SOURCE_HUB:
            self.browse_button.grid_remove()
            self.model_entry.grid_configure(columnspan=2)
        else:
            self.model_entry.grid_configure(columnspan=1)
            self.browse_button.grid()

    def model_changed(self):
        source, model = self.source.get(), self.model_path()
        self.hint.set(SOURCES[source][1])
        detected = detect_model_type(source, model) if model else None
        if detected:
            # SSD-1B looks like SDXL, so keep it if the user selected it
            if not (detected == TYPE_SDXL and self.model_type.get() == TYPE_SSD1B):
                self.model_type.set(detected)
            note = ", select SSD-1B if it is one" if detected == TYPE_SDXL else ""
            self.hint.set(f"Detected model type: {detected}{note}")

        self.set_status("Ready to convert." if model else "Choose a model to start.")
        self.suggest_name()

    def suggest_name(self):
        """Suggests a name until the user enters their own."""
        if self.name.get() != self.auto_name:
            return
        path = Path(self.model_path())
        base = path.stem if self.source.get() == SOURCE_FILE else path.name
        # FastSD CPU loads a model as SDXL only if "xl" is in the folder name
        if base and self.model_type.get() != TYPE_SD15 and "xl" not in base.lower():
            base += "-sdxl"
        self.auto_name = base + NAME_SUFFIX if base else ""
        self.name.set(self.auto_name)

    def model_path(self):
        # Paths copied with "Copy as path" in Explorer are quoted
        model = self.model.get().strip().strip('"')
        if model and self.source.get() != SOURCE_HUB:
            model = os.path.abspath(model)
        return model

    def browse_model(self):
        if self.source.get() == SOURCE_FILE:
            path = filedialog.askopenfilename(
                title="Choose a model file", filetypes=[("Safetensors model", "*.safetensors")]
            )
        else:
            path = filedialog.askdirectory(title="Choose a diffusers model folder", mustexist=True)
        if path:
            self.model.set(os.path.normpath(path))

    def browse_save_in(self):
        path = filedialog.askdirectory(
            title="Choose where to save the new model", initialdir=self.save_in.get()
        )
        if path:
            self.save_in.set(os.path.normpath(path))

    # Conversion

    def convert(self):
        source, model = self.source.get(), self.model_path()
        name, save_in = self.name.get().strip(), self.save_in.get().strip().strip('"')
        problem = find_problem(source, model, name, save_in)
        if problem:
            messagebox.showwarning("Check the settings", problem, parent=self.root)
            return
        self.output = os.path.join(os.path.abspath(save_in), name)
        self.clear_log()
        self.set_running(True)
        self.step = "Starting"
        self.start_time = time.monotonic()
        self.conversion = Conversion(
            source, model, self.model_type.get(), self.output, self.events
        )
        self.conversion.start()
        self.poll()

    def cancel(self):
        self.cancel_button.configure(state="disabled")
        self.set_status("Cancelling...")
        self.conversion.cancel()

    def poll(self):
        # The conversion can write thousands of lines at once. Add them to the log together
        # and limit the number of lines, so that the window always responds
        lines = []
        done = None
        while done is None and len(lines) < MAX_LINES_PER_POLL:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "done":
                done = event[1:]
            else:
                lines.append(event[1])

        for line in lines:
            if line.startswith("==> ") and line[4:] in STEPS:
                self.step = f"Step {STEPS.index(line[4:]) + 1} of {len(STEPS)}: {line[4:]}"
        if not self.conversion.cancelled:
            minutes, seconds = divmod(int(time.monotonic() - self.start_time), 60)
            self.set_status(f"{self.step}... {minutes}:{seconds:02}")
        self.write_log(lines)
        if done:
            self.finished(*done)
        else:
            self.root.after(100, self.poll)

    def finished(self, status, text):
        self.conversion = None
        self.set_running(False)
        if status == "ok":
            self.set_status(f"Done. Saved to {self.output}", "#107c10")
            self.open_button.pack(side="left")
        elif status == "cancelled":
            self.set_status("Cancelled.")
        else:
            self.set_status(f"Conversion failed. {text}", "#c42b1c")
            self.show_details(True)

    def set_running(self, running):
        for widget in self.inputs + [self.convert_button]:
            widget.configure(state="disabled" if running else "normal")
        self.cancel_button.configure(state="normal" if running else "disabled")
        if running:
            self.open_button.pack_forget()
            self.progress.grid()
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.grid_remove()

    def set_status(self, text, color=""):
        self.status.set(text)
        self.status_label.configure(foreground=color)

    def open_result(self):
        os.startfile(self.output)

    def close(self):
        if self.conversion:
            if not messagebox.askyesno(
                "Conversion is running", "Cancel the conversion and close?", parent=self.root
            ):
                return
            # The conversion can finish while the question is open
            if self.conversion:
                self.cancel()
                self.wait_and_close()
                return
        self.root.destroy()

    def wait_and_close(self):
        if self.conversion:
            self.root.after(100, self.wait_and_close)
        else:
            self.root.destroy()

    # Details

    def toggle_details(self):
        self.show_details(not self.details.winfo_ismapped())

    def show_details(self, show):
        if show:
            self.details.grid(row=11, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
            self.root.update_idletasks()
            self.scroll_log()
        else:
            self.details.grid_remove()
        self.details_button.configure(text="Hide details" if show else "Show details")

    def clear_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.progress_line_shown = False

    def write_log(self, lines):
        if not lines:
            return
        # Keep only the latest update of a progress bar instead of a line for each update
        kept = []
        replace_last = False
        for line in lines:
            is_progress_line = bool(PROGRESS_BAR_LINE.search(line))
            if is_progress_line and self.progress_line_shown:
                if kept:
                    kept.pop()
                else:
                    replace_last = True
            kept.append(line)
            self.progress_line_shown = is_progress_line

        self.log.configure(state="normal")
        if replace_last:
            self.log.delete("end-2l", "end-1l")
        self.log.insert("end", "".join(line + "\n" for line in kept))
        self.log.configure(state="disabled")
        self.scroll_log()

    def scroll_log(self):
        # Scrolling is very slow while the log is hidden, because it has no width to wrap to
        if self.details.winfo_ismapped():
            self.log.see("end")


def main():
    try:
        # Sharp text on high DPI screens
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    # There is no console, so show unexpected errors in a message box
    root.report_callback_exception = lambda kind, error, _: messagebox.showerror(
        "Unexpected error", f"{kind.__name__}: {error}"
    )
    App(root)
    root.update_idletasks()
    root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())
    root.mainloop()


if __name__ == "__main__":
    main()
