"""ScienceWorld task-family labels for JEPA probes/decoders.

Three families (macro-averaged later):
  conduct — test-conductivity*
  thermal — thermometer / melting / boil-melt-freeze / change-state
  find    — find-living/non-living/plant/animal

Other tasks may train the world model but are excluded from the family metrics.
"""
from __future__ import annotations

import re
from typing import Optional

THERMAL_TASKS = {
    'use-thermometer',
    'measure-melting-point-known-substance',
    'measure-melting-point-unknown-substance',
    'boil',
    'melt',
    'freeze',
    'change-the-state-of-matter-of',
}
FIND_TASKS = {
    'find-living-thing',
    'find-non-living-thing',
    'find-plant',
    'find-animal',
}

FAMILY_TARGETS = {
    'conduct': 'conduct_evidence',
    'thermal': 'thermal_reading',
    'find': 'find_progress',
}

DECODER_PROMPTS = {
    'conduct_evidence': (
        'In this ScienceWorld conductivity trial, is there circuit evidence '
        '(a connection update or a lit bulb)? Answer only yes or no.'
    ),
    'thermal_reading': (
        'Is a thermometer currently showing a numeric temperature reading? '
        'Answer only yes or no.'
    ),
    'find_progress': (
        'Has the agent picked up a non-orange object or moved a find-target '
        'to the red box? Answer only yes or no.'
    ),
}


def task_name(task_id: str) -> str:
    return task_id.split('/')[0]


def family_of(task_id: str) -> Optional[str]:
    name = task_name(task_id)
    if name.startswith('test-conductivity'):
        return 'conduct'
    if name in THERMAL_TASKS:
        return 'thermal'
    if name in FIND_TASKS:
        return 'find'
    return None


def inventory_items(inventory: str) -> list[str]:
    return [line.strip() for line in inventory.splitlines()[1:] if line.strip()]


def label_conduct_evidence(obs: str, inventory: str = '') -> bool:
    """True when the circuit is being wired or a bulb is lit."""
    text = obs or ''
    return ('is now connected to' in text.lower()
            or bool(re.search(r'light bulb, which is on', text)))


def label_thermal_reading(obs: str, inventory: str) -> bool:
    """True when a numeric thermometer reading is present in obs or inventory."""
    text = f'{obs}\n{inventory}'
    return bool(re.search(
        r'currently reading a temperature of -?\d+|measures a temperature of -?\d+',
        text,
        flags=re.I,
    ))


def label_find_progress(obs: str, inventory: str) -> bool:
    """True when carrying a non-orange item or delivering to the red box."""
    items = inventory_items(inventory)
    carrying = bool(items) and items != ['an orange']
    delivered = 'to the red box' in (obs or '').lower()
    return carrying or delivered


LABELERS = {
    'conduct': label_conduct_evidence,
    'thermal': label_thermal_reading,
    'find': label_find_progress,
}


def family_label(family: str, obs: str, inventory: str) -> bool:
    return LABELERS[family](obs, inventory)


def decoder_answer(value: bool) -> str:
    return 'yes' if value else 'no'
