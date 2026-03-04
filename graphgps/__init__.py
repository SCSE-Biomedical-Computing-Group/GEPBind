import os

# Avoid importing GraphGym registries when using GraphGPS layers standalone.
if os.getenv("GRAPHGPS_MINIMAL_IMPORT") == "1":
    __all__ = []
else:
    from .act import * # noqa
    from .config import * # noqa
    from .encoder import * # noqa
    from .head import * # noqa
    from .layer import * # noqa
    from .loader import * # noqa
    from .loss import * # noqa
    from .network import * # noqa
    from .optimizer import * # noqa
    from .pooling import * # noqa
    from .stage import * # noqa
    from .train import * # noqa
    from .transform import * # noqa
