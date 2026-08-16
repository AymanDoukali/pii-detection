"""Modal smoke test -- confirms Modal is wired up correctly (account auth,
CLI, and a function actually executing on Modal's cloud infrastructure)
before Week 2's real training job depends on it working.

CPU-only deliberately: this is a connectivity/setup check, not real
training, so there's no reason to spend GPU budget on it.

One-time setup (owner action -- this opens a browser login, Claude can't do
it):
    uv sync
    modal setup

Then run this script with:
    modal run scripts/modal_smoke_test.py
"""

import modal

# A Modal App is the top-level object that groups functions/images/etc. for
# one deployment unit -- its name is what shows up in the Modal dashboard.
app = modal.App("pii-gateway-smoke-test")

# Modal runs each function inside a container built from an Image spec, which
# is separate from your local .venv -- packages listed here are what's
# available INSIDE the Modal container, not on your machine.
# debian_slim() is Modal's minimal base image.
image = modal.Image.debian_slim(python_version="3.11")


@app.function(image=image, cpu=1)
def smoke_test() -> str:
    """Trivial function that actually runs on Modal's infrastructure.

    Returns:
        A string confirming where this code executed (Python version, OS) --
        proof this ran on Modal's container, not just locally.
    """
    import platform

    return f"Modal smoke test OK -- Python {platform.python_version()} on {platform.system()}"


@app.local_entrypoint()
def main() -> None:
    """Entry point `modal run` calls locally.

    @app.local_entrypoint() marks this as the function that runs on your
    own machine when you invoke `modal run scripts/modal_smoke_test.py` --
    it's what triggers the actual remote dispatch. Calling
    smoke_test.remote() (rather than smoke_test() directly) is what sends
    the function to run on Modal's cloud infrastructure instead of locally.
    """
    result = smoke_test.remote()
    print(result)
