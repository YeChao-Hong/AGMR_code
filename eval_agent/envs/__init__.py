from .base import BaseEnv
from .sciworld_env import SciWorldEnv
from .alfworld_env import AlfWorldEnv

try:
    from .webshop_env import WebShopEnv
except ModuleNotFoundError as exc:
    if exc.name != "webshop":
        raise

    class WebShopEnv(BaseEnv):
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "WebShopEnv requires the optional `webshop` package. "
                "Install the WebShop environment before running --exp_config webshop."
            ) from exc
