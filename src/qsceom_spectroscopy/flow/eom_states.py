"""EOM-state stage shared by all spectroscopy workflows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsceom_spectroscopy.types import Excitation


@dataclass(frozen=True)
class StateLocator:
    """Identify one state within an EOM channel and irrep block."""

    channel_label: str
    irrep_label: str
    state_index: int


@dataclass(frozen=True)
class IrrepStateBlock:
    """One irrep block of EOM eigenstates."""

    irrep_label: str
    excitation_operators: tuple[Excitation, ...]
    state_energies_hartree: np.ndarray
    eigenvectors: np.ndarray | None
    spin_labels: tuple[str, ...]
    spin_multiplicities: tuple[int | None, ...]


@dataclass(frozen=True)
class ChannelStateSet:
    """One EOM channel, such as core-excited, core-ionized, or double-ionized."""

    channel_label: str
    electron_count_change: int
    active_spatial_orbitals: tuple[int, ...]
    state_blocks: tuple[IrrepStateBlock, ...]
    selected_state: StateLocator | None = None

    def irrep_block(self, irrep_label: str) -> IrrepStateBlock:
        """Return the requested irrep block or raise ``KeyError``."""

        for state_block in self.state_blocks:
            if state_block.irrep_label == irrep_label:
                return state_block
        raise KeyError(f"irrep block {irrep_label!r} missing from channel {self.channel_label!r}")


@dataclass(frozen=True)
class EomStateSet:
    """All EOM channels required by one workflow."""

    channels: tuple[ChannelStateSet, ...]

    def channel(self, channel_label: str) -> ChannelStateSet:
        """Return the requested EOM channel or raise ``KeyError``."""

        for state_channel in self.channels:
            if state_channel.channel_label == channel_label:
                return state_channel
        raise KeyError(f"EOM channel {channel_label!r} is not available")


def validate_irrep_state_block(state_block: IrrepStateBlock) -> None:
    """Validate state counts and eigenvector axes within one irrep block."""

    if state_block.state_energies_hartree.ndim != 1:
        raise ValueError("state_energies_hartree must be one-dimensional")
    if not np.all(np.isfinite(state_block.state_energies_hartree)):
        raise ValueError("state_energies_hartree must contain only finite values")
    state_count = int(state_block.state_energies_hartree.shape[0])
    if len(state_block.spin_labels) != state_count:
        raise ValueError("spin_labels length must match the state count")
    if len(state_block.spin_multiplicities) != state_count:
        raise ValueError("spin_multiplicities length must match the state count")
    if state_block.eigenvectors is not None:
        if state_block.eigenvectors.ndim != 2:
            raise ValueError("eigenvectors must be two-dimensional")
        if state_block.eigenvectors.shape[1] != state_count:
            raise ValueError("eigenvectors columns must match the state count")
        if len(state_block.excitation_operators) != state_block.eigenvectors.shape[0]:
            raise ValueError("eigenvectors rows must match the excitation-operator count")
        if not np.all(np.isfinite(state_block.eigenvectors)):
            raise ValueError("eigenvectors must contain only finite values")


def validate_eom_state_set(eom_states: EomStateSet) -> None:
    """Validate every irrep block in an EOM state collection."""

    channel_labels = [channel.channel_label for channel in eom_states.channels]
    if len(channel_labels) != len(set(channel_labels)):
        raise ValueError("EOM channel labels must be unique")
    for channel in eom_states.channels:
        block_labels = [block.irrep_label for block in channel.state_blocks]
        if len(block_labels) != len(set(block_labels)):
            raise ValueError(f"irrep labels must be unique in channel {channel.channel_label!r}")
        for state_block in channel.state_blocks:
            validate_irrep_state_block(state_block)
        if channel.selected_state is not None:
            selected = channel.selected_state
            if selected.channel_label != channel.channel_label:
                raise ValueError("selected-state channel label does not match its channel")
            block = channel.irrep_block(selected.irrep_label)
            if selected.state_index < 0 or selected.state_index >= len(
                block.state_energies_hartree
            ):
                raise ValueError("selected-state index is outside its irrep block")


__all__ = [
    "ChannelStateSet",
    "EomStateSet",
    "IrrepStateBlock",
    "StateLocator",
    "validate_eom_state_set",
    "validate_irrep_state_block",
]
