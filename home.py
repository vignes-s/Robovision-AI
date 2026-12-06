"""Dashboard page: home summary."""

from __future__ import annotations

from dashboard.ui import hero, metric_card
from config import IMAGE_CATEGORIES


def render() -> None:
    hero("RoboVision AI · Visual Task Factory",
         "Synthetic industrial imagery → grounded visual questions → verifiable evaluation.")