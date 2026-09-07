"""titan_hcl/core/kernel_interface.py — KernelView typed Protocol."""
from typing import Protocol, runtime_checkable


@runtime_checkable
class KernelView(Protocol):
    """Read-only facade for TitanKernel state."""

    # --- Infrastructure (L0-owned foundational services) ---

    @property
    def bus(self) -> object:
        """DivineBus instance — unified IPC backbone."""
        ...

    @property
    def guardian(self) -> object:
        """Guardian instance — module supervisor."""
        ...


    @property
    def registry_bank(self) -> object:
        """RegistryBank instance — /dev/shm state registry framework."""
        ...

    # --- Identity + network (may be None in limbo mode) ---

    @property
    def soul(self) -> object:
        """SovereignSoul or None (limbo mode)."""
        ...

    @property
    def network(self) -> object:
        """HybridNetworkClient or None (limbo mode)."""
        ...

    # --- Health monitors (always present) ---

    @property
    def disk_health(self) -> object:
        """DiskHealthMonitor instance."""
        ...

    @property
    def bus_health(self) -> object:
        """BusHealthMonitor instance."""
        ...

    # --- Identity + config metadata ---

    @property
    def config(self) -> dict:
        """Read-only view of the full merged config (config.toml + ~/.titan/secrets.toml). Mutation is discouraged;
        dynamic updates flow via SHM (the kernel config daemon re-seeds slots on a config edit; workers re-apply on
        heartbeat) —.
        """
        ...

    @property
    def titan_id(self) -> str:
        """"""
        ...

    @property
    def limbo_mode(self) -> bool:
        """True if no keypair could be resolved — degraded operation."""
        ...


__all__ = ["KernelView"]
