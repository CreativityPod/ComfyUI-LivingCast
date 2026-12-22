import sys

from .node import LivingCast
from .api_node import LivingCastApi

NODE_CLASS_MAPPINGS = {"LivingCastFLOAT": LivingCast, "LivingCastApi": LivingCastApi}
NODE_DISPLAY_NAME_MAPPINGS = {
    "LivingCastFLOAT": "Living Cast • FLOAT to MP4",
    "LivingCastApi": "Living Cast • API",
}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

# Standalone tools and unit tests import the package without a running ComfyUI server.
_server = getattr(getattr(sys.modules.get("server"), "PromptServer", None), "instance", None)
if _server is not None:
    from .api import register_routes
    register_routes(_server)
