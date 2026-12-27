# Hardware

| | Processors | Memory | Disk |
|---|---|---|---|
| **The least** | 2 | 6 GB | 20 GB free |
| **Comfortable** | 4 | 8 GB | 40 GB |
| **With a language model at home** | 4, and a graphics card for the model | 8 GB, plus what the model needs | 40 GB, plus the model |

Titan himself does not need a graphics card. A language model of your own does: with every question it reads a few thousand words of his state and
memories before it says the first one. On an ordinary processor that takes longer than anybody waits for an answer.

## Measured

A new Titan on 4 processors, right after his birth, with the full installation:

| | |
|---|---|
| **His memory** | 4.1 GB. With the system and the search service about 5 GB |
| **While he is installed** | 2 GB at most |
| **His programs and packages on disk** | about 3 GB, and 5 GB that he keeps in reserve: if the disk ever fills up, he gives them back and can still save himself |
| **A question to a very small model at home** (0.5 billion parameters, two processors, no graphics card) | 50 seconds, and the answers were poor |

He grows: the first Titan has 11 GB of memories after not quite nine months.

## System

| | |
|---|---|
| **Ubuntu 24.04** | tested with every release |
| **Other versions of Ubuntu, Debian** | need Python 3.12, no older and no newer one: his packages are tested with it. The installer says so and stops |
| **Other Linux with systemd** | may work with Python 3.12; you install the packages by hand |
| **ARM (Raspberry Pi, Apple)** | not with the ready-made programs, they are built for x86_64 |
| **Windows, macOS** | no; use a virtual machine or a rented server |

## Where to put him

He should run without interruption: a small server at home or a rented one. He is not made for a laptop that sleeps when you close it. If the machine is
switched off, he sleeps through it and goes on from his last save.

A young Titan needs little disk. It grows with what he lives through; the one that has lived since April 2026 has filled about 11 GB.

[Get started](../getting-started.md) · [Language models](../inference-providers.md)
