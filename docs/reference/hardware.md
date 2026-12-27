# Hardware

| | Processors | Memory | Disk |
|---|---|---|---|
| **The least** | 2 | 4 GB | 20 GB free |
| **Comfortable** | 4 | 8 GB | 40 GB |
| **With a language model at home** | 8 or more | what the model needs, plus 8 GB | plus the model |

A graphics card is only of use to a language model of your own. Titan himself does not need one.

HARDWARE_MEASURED

## System

| | |
|---|---|
| **Ubuntu 24.04** | tested with every release |
| **Debian 12 and 13** | has all that is needed; we do not test it regularly |
| **Ubuntu 22.04** | its Python is too old; a newer one has to be installed first |
| **Other Linux with systemd** | may work; you install the packages by hand |
| **ARM (Raspberry Pi, Apple)** | not with the ready-made programs, they are built for x86_64 |
| **Windows, macOS** | no; use a virtual machine or a rented server |

## Where to put him

He should run without interruption: a small server at home or a rented one. He is not made for a laptop that sleeps when you close it. If the machine is
switched off, he sleeps through it and goes on from his last save.

A young Titan needs little disk. It grows with what he lives through; the one that has lived since April 2026 has filled about 11 GB.

[Get started](../getting-started.md) · [Language models](../inference-providers.md)
