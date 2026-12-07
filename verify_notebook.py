"""Validate and execute safe default notebook cells using the project interpreter."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
temp = root / "tmp" / "notebook-check"
temp.mkdir(parents=True, exist_ok=True)
os.environ["JUPYTER_RUNTIME_DIR"] = str(temp)
os.environ["IPYTHONDIR"] = str(temp / "ipython")
os.environ["MPLCONFIGDIR"] = str(temp / "matplotlib")
nb = nbformat.read(root / "compression_lab.ipynb", as_version=4)
nbformat.validate(nb)
client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(root)}})
client.execute()
nbformat.write(nb, root / "compression_lab.ipynb")
print("Validated and executed all default cells without errors.")
