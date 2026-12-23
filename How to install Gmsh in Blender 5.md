# Installing `gmsh` for Blender 5

The advanced features of this add-on require the external [`gmsh`](https://gmsh.info) Python library. Because Blender uses its own bundled Python interpreter, you must install the package directly into Blender's Python environment rather than your system-wide Python.

Below are two installation methods: the easiest method (via Blender's built-in console) and the manual method (via your OS terminal).

> [!IMPORTANT]
> **Windows Users:** Make sure to run Blender (or your terminal) **as Administrator** during installation so Python has permission to write to the `Program Files` directory.

---

## Method 1: Blender Python Console (Recommended)

This is the fastest method and works identically on **Windows, macOS, and Linux**.

1. **Launch Blender 5** *(as Administrator on Windows)*.
2. Switch to the **Scripting** workspace in the top menu bar.
3. Locate the **Python Console** panel (bottom-left, showing the `>>>` prompt).
4. Paste the following command and press **Enter**:
   ```python
   import subprocess, sys; subprocess.check_call([sys.executable, "-m", "pip", "install", "gmsh"])
   ```
5. Wait for the download and installation to complete *(Blender may briefly freeze while downloading — this is expected)*. Once the console prints `0` and returns to `>>>`, the installation is done.
6. **Restart Blender** normally and enable the add-on.

---

## Method 2: OS Terminal / Command Prompt

If you prefer using a terminal or encounter permission issues inside Blender, expand the instructions for your operating system below:

<details>
<summary><b>🪟 Windows (Command Prompt / PowerShell)</b></summary>

1. Open **Command Prompt (`cmd`)** or **PowerShell** as Administrator.
2. Navigate to Blender's bundled Python `bin` directory *(adjust the path if Blender is installed in a custom location)*:
   ```cmd
   cd "C:\Program Files\Blender Foundation\Blender 5.0\5.0\python\bin"
   ```
3. Install `gmsh`:
   ```cmd
   .\python.exe -m pip install gmsh
   ```

</details>

<details>
<summary><b>🍎 macOS (Terminal)</b></summary>

1. Open the **Terminal** app.
2. Run the installation command *(assuming Blender is in your `/Applications` folder)*:
   ```bash
   /Applications/Blender.app/Contents/Resources/5.0/python/bin/python3.11 -m pip install gmsh
   ```
   > **Tip:** If the Python version in the `bin` folder differs from `python3.11`, type `python` and press `Tab` to auto-complete the exact filename.

</details>

<details>
<summary><b>🐧 Linux (Terminal)</b></summary>

1. Open your terminal and navigate to your extracted Blender directory:
   ```bash
   cd /path/to/blender-5.0/5.0/python/bin
   ```
2. Install `gmsh`:
   ```bash
   ./python3.11 -m pip install gmsh
   ```

</details>

---

## Verification

To confirm `gmsh` is properly installed, open Blender's **Python Console** and run:

```python
import gmsh; print(gmsh.__version__)
```

If it outputs a version number (e.g., `4.13.1`) with no `ModuleNotFoundError`, you are ready to go.

---

## Troubleshooting

| Issue | Solution |
| :--- | :--- |
| `PermissionError` or `Access is denied` | Restart Blender or your terminal **as Administrator** (Windows) or check folder write permissions. |
| `No module named pip` | Run `import ensurepip; ensurepip.bootstrap()` in Blender's Python Console, then retry the `pip install` command. |
| Add-on still says `gmsh` is missing | Fully close and reopen Blender after installation so it reloads the Python environment. |
