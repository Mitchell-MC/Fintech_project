"""The dashboard states screenshotted by the visual-regression harness.

The dashboard reads the gold Delta table and degrades to an explicit empty
state when it's missing (see app.py's load_gold()), so these states are
reachable without Kafka/Redis/the streaming pipeline running -- just the
Streamlit process itself.
"""
from dataclasses import dataclass
from typing import Callable

from playwright.sync_api import Page


@dataclass
class DashboardState:
    name: str
    apply: Callable[[Page], None]


def _default_view(page: Page) -> None:
    pass


def _pii_passphrase_entered(page: Page) -> None:
    page.locator('input[type="password"]').first.fill("wrong-passphrase-for-visual-test")
    page.keyboard.press("Tab")


STATES = [
    DashboardState("default_empty_state", _default_view),
    DashboardState("sidebar_passphrase_entered", _pii_passphrase_entered),
]
