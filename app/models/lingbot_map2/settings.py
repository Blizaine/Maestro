# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
from models.recon3d.settings import MAX_FRAMES, MAX_POINTS

ARCH = "lingbot_map2"
CONFIG_FILE = "lingbot_map2.json"
SETTINGS = [
    dict(MAX_FRAMES, default=32, min=8, max=1024),
    dict(MAX_POINTS, label="Max Points (shared evenly across views)"),
    {"id": "confidence", "name": "Confidence", "label": "Minimum Point Confidence", "type": "float",
     "default": 1.5, "min": 1.0, "max": 5.0, "inc": 0.1},
    {"id": "export_depth", "name": "Depth Maps", "label": "Save Per-View Depth and Confidence (.npz)", "type": "dropdown", "choices": [("Off", 0), ("On", 1)], "default": 0},
]
DEFAULTS = {setting["id"]: setting["default"] for setting in SETTINGS}


def normalize_settings(custom_settings=None):
    """Normalize dropdown values before using them as feature flags."""
    settings = DEFAULTS | (custom_settings or {})
    value = settings.get("export_depth", DEFAULTS["export_depth"])
    if value is None:
        value = DEFAULTS["export_depth"]
    if isinstance(value, bool):
        enabled = value
    elif isinstance(value, (int, float)) and value in (0, 1):
        enabled = bool(value)
    elif isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"0", "off", "false", "no", "disabled"}:
            enabled = False
        elif normalized in {"1", "on", "true", "yes", "enabled"}:
            enabled = True
        else:
            raise ValueError("Depth export must be Off (0) or On (1).")
    else:
        raise ValueError("Depth export must be Off (0) or On (1).")
    settings["export_depth"] = enabled
    return settings


INFOS = """### Capture a Scene

Supply at least eight overlapping views of one static scene, in camera order. Add separate photos in order, followed by an optional reference video. Video frames are sampled evenly. The first photo, or the video when used alone, sets the framing. Inputs are resized to a 512-pixel long edge and a short edge rounded to the nearest 16 pixels; views with a different aspect ratio are centre-cropped. Slow camera motion and clear texture help tracking.

### Reconstruction

The scene archive includes a 3D Gaussian splat, a coloured point cloud, and camera poses. Scene scale is relative.

- Raise **Minimum Point Confidence** to remove uncertain surfaces.
- Raise **Max Points** to show finer detail. The point budget is divided evenly across views.
- Enable **Save Per-View Depth and Confidence** to include depth and confidence maps in an NPZ file."""
DEEPY_INFOS = ("Use ordered photos, a reference video, or both. At least eight views are required. Video frames are sampled evenly and combined after the photos. "
               "The first photo or video sets the aspect ratio. Inputs are resized to a 512-pixel long edge and a short edge rounded to the nearest 16 pixels. "
               "Outputs are a relative-scale splat PLY, point PLY and camera JSON. export_depth=1 adds per-view depth and confidence to an NPZ.")
SPECIALITY = {"name": "streaming scene reconstruction", "aliases": ["photogrammetry", "point cloud", "camera tracking", "video to 3D"],
              "description": "Estimates relative scene geometry and a camera trajectory from an ordered camera pass."}
