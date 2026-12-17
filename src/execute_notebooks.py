"""Execute and save notebooks through Jupyter's in-process Python kernel."""
import argparse
from pathlib import Path

from ipykernel.inprocess.manager import InProcessKernelManager
import nbformat
from nbformat.v4 import output_from_msg

from .paths import ROOT


def execute(path):
    notebook = nbformat.read(path, as_version=4)
    manager = InProcessKernelManager()
    manager.start_kernel()
    shell_class = type(manager.kernel.shell)
    client = manager.client()
    client.start_channels()
    try:
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            message_id = client.execute(cell.source)
            reply = client.get_shell_msg(timeout=60)["content"]
            cell.execution_count = reply["execution_count"]
            cell.outputs = []
            while True:
                message = client.get_iopub_msg(timeout=60)
                kind = message["msg_type"]
                parent = message["parent_header"].get("msg_id")
                # In-process stdout and stderr can arrive without a parent header.
                if parent != message_id and not (kind == "stream" and parent is None):
                    continue
                if kind in {"stream", "display_data", "execute_result", "error"}:
                    cell.outputs.append(output_from_msg(message))
                if kind == "status" and message["content"]["execution_state"] == "idle":
                    break
            if reply["status"] != "ok":
                raise RuntimeError(f"{path.name}\n" + "\n".join(reply.get("traceback", [])))
    finally:
        client.stop_channels()
        manager.shutdown_kernel()
        shell_class.clear_instance()
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()
    for path in args.paths or sorted((ROOT / "notebooks").glob("*.ipynb")):
        execute(path)
