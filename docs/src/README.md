# Bloqade Lanes

Bloqade Lanes is a component of QuEra's Neutral Atom SDK. It compiles quantum circuits down to physical atom movement instructions for neutral atom quantum processors.

For the [compilation guide](https://bloqade.quera.com/docs/compile/),
[zone diagrams](https://bloqade.quera.com/docs/compile/defining-architectures/zone-centric-concepts/)
and [Python API](https://bloqade.quera.com/docs/reference/bloqade/stable/generated/bloqade/lanes/),
see the Bloqade documentation.

## What's in this book

- **[Architecture Specification](arch/archspec.md)** — the `ArchSpec` JSON format that defines device topology, transport buses, zones, and AOD paths
- **[Instruction Quick Reference](bytecode/inst-quick-ref.md)** — compact summary of all 24 instructions with opcodes and stack effects
- **[Instruction Set](bytecode/inst-spec.md)** — the fixed-width instruction encoding, opcode layout, and per-instruction reference
- **[CLI Reference](bytecode/cli.md)** — the `bloqade-bytecode` CLI tool for assembling, disassembling, and validating bytecode programs

## Crate documentation

The Rust API documentation is generated separately via `cargo doc`:

- [`bloqade-lanes-bytecode-core`](api/bloqade_lanes_bytecode_core/index.html) — pure Rust: bytecode format, arch spec, validation
- [`bloqade-lanes-bytecode-cli`](api/bloqade_lanes_bytecode/index.html) — CLI tool and C library

## Repository

Source code: [github.com/QuEraComputing/bloqade-lanes](https://github.com/QuEraComputing/bloqade-lanes)
