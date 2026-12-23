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

from lora import (
    TYPE_SD15,
    TYPE_SDXL,
    TYPE_SSD1B,
    LoraError,
    check_lora_file,
    parse_hub_lora,
    read_safetensors_header,
)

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

TYPE_ARGS = {TYPE_SD15: [], TYPE_SDXL: ["--sdxl"], TYPE_SSD1B: ["--ssd-1b"]}

DISTILL_LCM = "lcm"
DISTILL_DMD2 = "dmd2"
# Value: (button text, hint, name suffix)
DISTILL_LORAS = {
    DISTILL_LCM: ("LCM", "Works with SD 1.5, SDXL and SSD-1B models", "-lcm-openvino"),
    DISTILL_DMD2: (
        "DMD2",
        "SDXL only. Better images in 4 steps, use guidance scale 1.0. Non-commercial license",
        "-dmd2-openvino",
    ),
}


def conversion_steps(lora, distill, weight_format, npu):
    """The steps that lcm-convert.py prints."""
    steps = ["Loading model"]
    if lora:
        steps = ["Checking LoRA", *steps, "Adding LoRA"]
    steps += [f"Adding {DISTILL_LORAS[distill][0]} LoRA", "Saving LCM model", "Converting to OpenVINO"]
    if weight_format in ("int8", "int4"):
        steps.append("Compressing weights")
    if npu:
        steps.append("Preparing NPU model")
    return steps


WEIGHT_FORMATS = {
    "fp32": "Original quality, largest files",
    "fp16": "Half the size of FP32, almost the same quality",
    "int8": "About a quarter of the size of FP32, small quality loss",
    "int4": "Smallest files, can lower the image quality",
}

# FastSD CPU uses its NPU pipeline only if "square" is in the folder name
NPU_NAME = "square"
NPU_SUFFIX = "-lcm-square-openvino"

MAX_LINES_PER_POLL = 500
TERMINAL_CODE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PROGRESS_BAR_LINE = re.compile(r"\d+%\|")
ERROR_LINE = re.compile(r"^[\w.]*(Error|Exception|Interrupt)\b.*")


def detect_model_type(source, model):
    """Returns SD 1.5 or SDXL, or None if unknown. SSD-1B is reported as SDXL."""
    try:
        if source == SOURCE_FILE:
            keys = read_safetensors_header(model)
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


def find_problem(source, model, model_type, distill, name, save_in):
    """Returns a message for the user, or None if the conversion can start."""
    if not model:
        return "Choose a model to convert."
    if distill == DISTILL_DMD2 and model_type != TYPE_SDXL:
        return f"DMD2 is only for SDXL models.\nSelect LCM for {model_type} models."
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
    # FastSD CPU loads a model as SDXL only if "xl" is in the folder name
    if model_type != TYPE_SD15 and "xl" not in name.lower():
        return (
            f'The name of an {model_type} model must contain "xl",\n'
            "otherwise FastSD CPU can not load it."
        )
    if not os.path.isdir(save_in):
        return "Choose an existing folder to save the new model in."
    if os.path.exists(os.path.join(save_in, name)):
        return f'"{name}" already exists in this folder.\nEnter another name.'
    return None


def find_npu_problem(model_type, weight_format, name):
    """Returns a message for the user, or None if the model can be made for the NPU."""
    if model_type != TYPE_SD15:
        return f"Only SD 1.5 models can be made for the NPU, not {model_type} models."
    if weight_format != "fp16":
        return "Models for the NPU use the FP16 weight format.\nSelect FP16."
    if NPU_NAME not in name.lower():
        return (
            f'The name of an NPU model must contain "{NPU_NAME}",\n'
            "otherwise FastSD CPU can not run it on the NPU."
        )
    return None


def find_lora_problem(lora, strength, model_type):
    """Returns a message for the user, or None if the LoRA can be used.

    A LoRA on Hugging Face is checked by lcm-convert.py after it is downloaded.
    """
    if not lora:
        return "Choose a LoRA, or turn off the LoRA option."
    try:
        if not 0 < float(strength) <= 2:
            raise ValueError
    except ValueError:
        return "The LoRA strength must be a number from 0.1 to 2."
    if model_type == TYPE_SSD1B:
        return "A LoRA can not be added to SSD-1B models."
    if os.path.isfile(lora):
        try:
            check_lora_file(lora, model_type)
        except LoraError as error:
            return str(error)
    elif not parse_hub_lora(lora):
        return f"LoRA file not found:\n{lora}"
    return None


class Conversion(threading.Thread):
    """Runs lcm-convert.py and reports ("line", text) and ("done", status, text) events.

    Everything is written to a temporary folder next to the result. The result is moved
    into place only when the conversion succeeds and the temporary folder is deleted.
    """

    def __init__(self, source, model, model_type, distill, lora, weight_format, npu, output, events):
        super().__init__(daemon=True)
        self.source = source
        self.model = model
        self.model_type = model_type
        self.distill = distill
        self.lora = lora  # (file or Hugging Face id, strength) or None
        self.weight_format = weight_format
        self.npu = npu
        self.output = Path(output)
        self.events = events
        self.process = None
        self.cancelled = False
        self.lock = threading.Lock()

    def command(self):
        command = [str(PYTHON), str(CONVERT_SCRIPT), "--name", "lcm", "--openvino", "ov"]
        command += ["--model", self.model] + TYPE_ARGS[self.model_type]
        command += ["--distill", self.distill, "--weight-format", self.weight_format]
        if self.source == SOURCE_HUB:
            command.append("--huggingface")
        if self.npu:
            command.append("--npu")
        if self.lora:
            command += ["--lora", self.lora[0], "--lora-strength", self.lora[1]]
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
        self.distill = tk.StringVar(value=DISTILL_LCM)
        self.distill_hint = tk.StringVar()
        self.use_lora = tk.BooleanVar(value=False)
        self.lora = tk.StringVar()
        self.lora_strength = tk.StringVar(value="0.8")
        self.weight_format = tk.StringVar(value="fp32")
        self.weight_hint = tk.StringVar()
        self.npu = tk.BooleanVar(value=False)
        self.name = tk.StringVar()
        self.save_in = tk.StringVar(value=str(APP_DIR))
        self.hint = tk.StringVar()
        self.status = tk.StringVar(value="Choose a model to start.")

        self.inputs = []
        self.build()
        self.source_changed()
        self.distill_changed()
        self.weight_format_changed()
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

        self.label(5, "Few-step LoRA")
        distills = ttk.Frame(self)
        distills.grid(row=5, column=1, columnspan=2, sticky="w", pady=4)
        for value, (text, _, _) in DISTILL_LORAS.items():
            self.radio(distills, text, self.distill, value, self.distill_changed)
        ttk.Label(self, textvariable=self.distill_hint, style="Hint.TLabel").grid(
            row=6, column=1, columnspan=2, sticky="w", pady=(0, 8)
        )

        self.label(7, "LoRA (optional)")
        lora_check = ttk.Checkbutton(
            self,
            text="Add a style or character LoRA",
            variable=self.use_lora,
            command=self.use_lora_changed,
        )
        lora_check.grid(row=7, column=1, columnspan=2, sticky="w", pady=4)
        self.inputs.append(lora_check)
        self.build_lora()

        self.label(9, "Weight format")
        formats = ttk.Frame(self)
        formats.grid(row=9, column=1, columnspan=2, sticky="w", pady=4)
        for value in WEIGHT_FORMATS:
            self.radio(
                formats, value.upper(), self.weight_format, value, self.weight_format_changed
            )
        ttk.Label(self, textvariable=self.weight_hint, style="Hint.TLabel").grid(
            row=10, column=1, columnspan=2, sticky="w", pady=(0, 8)
        )

        self.label(11, "Intel NPU")
        npu_check = ttk.Checkbutton(
            self,
            text="Make the model for the NPU of Intel Core Ultra (SD 1.5, 512x512 images)",
            variable=self.npu,
            command=self.npu_changed,
        )
        npu_check.grid(row=11, column=1, columnspan=2, sticky="w", pady=4)
        self.inputs.append(npu_check)

        self.label(12, "New model name")
        self.entry(12, self.name, columnspan=2)
        self.label(13, "Save in")
        self.entry(13, self.save_in)
        self.button(13, "Browse...", self.browse_save_in)

        actions = ttk.Frame(self)
        actions.grid(row=14, column=0, columnspan=3, sticky="ew", pady=(20, 12))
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
        self.progress.grid(row=15, column=0, columnspan=3, sticky="ew")
        # Shown only while converting, keep its space so that the window does not jump
        self.rowconfigure(15, minsize=self.progress.winfo_reqheight())
        self.progress.grid_remove()
        self.status_label = ttk.Label(self, textvariable=self.status, wraplength=560)
        self.status_label.grid(row=16, column=0, columnspan=3, sticky="w", pady=(8, 4))

        self.details_button = ttk.Button(self, text="Show details", command=self.toggle_details)
        self.details_button.grid(row=17, column=0, sticky="w", pady=(4, 0))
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
        self.rowconfigure(18, weight=1)

    def build_lora(self):
        """Shown only if the LoRA option is on."""
        self.lora_frame = ttk.Frame(self)
        self.lora_frame.columnconfigure(0, weight=1)
        entry = ttk.Entry(self.lora_frame, textvariable=self.lora)
        entry.grid(row=0, column=0, sticky="ew")
        browse = ttk.Button(self.lora_frame, text="Browse...", command=self.browse_lora)
        browse.grid(row=0, column=1, padx=(8, 0))
        ttk.Label(
            self.lora_frame,
            text="A .safetensors file (Civitai) or a Hugging Face id, for example nerijs/pixel-art-xl",
            style="Hint.TLabel",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 6))
        strength = ttk.Frame(self.lora_frame)
        strength.grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(strength, text="Strength").pack(side="left", padx=(0, 8))
        spinbox = ttk.Spinbox(
            strength, textvariable=self.lora_strength, from_=0.1, to=2, increment=0.1, width=5
        )
        spinbox.pack(side="left")
        self.inputs += [entry, browse, spinbox]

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
        suffix = NPU_SUFFIX if self.npu.get() else DISTILL_LORAS[self.distill.get()][2]
        self.auto_name = base + suffix if base else ""
        self.name.set(self.auto_name)

    def distill_changed(self):
        self.distill_hint.set(DISTILL_LORAS[self.distill.get()][1])
        self.suggest_name()

    def use_lora_changed(self):
        if self.use_lora.get():
            self.lora_frame.grid(row=8, column=1, columnspan=2, sticky="ew", pady=(0, 8))
        else:
            self.lora_frame.grid_remove()

    def weight_format_changed(self):
        self.weight_hint.set(WEIGHT_FORMATS[self.weight_format.get()])

    def npu_changed(self):
        if self.npu.get():
            self.weight_format.set("fp16")
            self.weight_format_changed()
        self.suggest_name()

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

    def browse_lora(self):
        path = filedialog.askopenfilename(
            title="Choose a LoRA file", filetypes=[("Safetensors LoRA", "*.safetensors")]
        )
        if path:
            self.lora.set(os.path.normpath(path))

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
        distill = self.distill.get()
        problem = find_problem(source, model, self.model_type.get(), distill, name, save_in)
        weight_format, npu = self.weight_format.get(), self.npu.get()
        if npu:
            problem = problem or find_npu_problem(self.model_type.get(), weight_format, name)
        lora = None
        if self.use_lora.get():
            lora = (self.lora.get().strip().strip('"'), self.lora_strength.get().strip())
            problem = problem or find_lora_problem(*lora, self.model_type.get())
            # The script runs in another folder
            if os.path.isfile(lora[0]):
                lora = (os.path.abspath(lora[0]), lora[1])
        if problem:
            messagebox.showwarning("Check the settings", problem, parent=self.root)
            return
        self.output = os.path.join(os.path.abspath(save_in), name)
        self.clear_log()
        self.set_running(True)
        self.steps = conversion_steps(lora, distill, weight_format, npu)
        self.step = "Starting"
        self.start_time = time.monotonic()
        self.conversion = Conversion(
            source,
            model,
            self.model_type.get(),
            distill,
            lora,
            weight_format,
            npu,
            self.output,
            self.events,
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
            if line.startswith("==> ") and line[4:] in self.steps:
                number = self.steps.index(line[4:]) + 1
                self.step = f"Step {number} of {len(self.steps)}: {line[4:]}"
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
            self.set_status(f"Conversion failed. {text.removeprefix('Error: ')}", "#c42b1c")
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
            self.details.grid(row=18, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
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
