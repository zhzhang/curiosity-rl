"""A tiny original iNES program used to smoke-test the emulator.

It is not Super Mario Bros. It waits two vblanks, writes one backdrop
palette entry, turns background rendering on, and spins. Tests use it when
they need a legal ROM that this repo can generate without shipping cartridge
bytes.
"""

from __future__ import annotations

from pathlib import Path

# Hand-assembled 6502. Reset enters at $C000, paints the backdrop, and spins.
# NMI and IRQ land on RTI. The loop address is patched after the bytes are fixed.
_PROGRAM = bytes(
    [
        0x78,  # SEI
        0xD8,  # CLD
        0xA2, 0xFF,  # LDX #$FF
        0x9A,  # TXS
        0xA9, 0x00,  # LDA #$00
        0x8D, 0x00, 0x20,  # STA $2000
        0x8D, 0x01, 0x20,  # STA $2001
        0xA9, 0x3F,  # LDA #$3F
        0x8D, 0x06, 0x20,  # STA $2006
        0xA9, 0x00,  # LDA #$00
        0x8D, 0x06, 0x20,  # STA $2006
        0xA2, 0x20,  # LDX #$20
        0xA9, 0x16,  # LDA #$16
        0x8D, 0x07, 0x20,  # STA $2007
        0xCA,  # DEX
        0xD0, 0xFA,  # BNE -6
        0xA9, 0x1E,  # LDA #$1E
        0x8D, 0x01, 0x20,  # STA $2001
        0x4C, 0x00, 0xC0,  # JMP, target patched to this instruction
        0x40,  # RTI
    ]
)


def write_solid_rom(path: str | Path) -> Path:
    """Write a mapper-0 ROM that fills the backdrop with palette entry $16."""
    program = bytearray(_PROGRAM)
    # The JMP is the three bytes before the final RTI. Point it at itself.
    jump = len(program) - 4
    program[jump + 1] = jump & 0xFF
    program[jump + 2] = 0xC0
    rti = len(program) - 1
    prg = bytearray(16 * 1024)
    prg[: len(program)] = program
    prg[0x3FFA:0x3FFC] = bytes((rti & 0xFF, 0xC0))
    prg[0x3FFC:0x3FFE] = bytes((0x00, 0xC0))
    prg[0x3FFE:0x4000] = bytes((rti & 0xFF, 0xC0))
    header = bytes((0x4E, 0x45, 0x53, 0x1A, 0x01, 0x01, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0))
    destination = Path(path)
    destination.write_bytes(header + bytes(prg) + bytes(8 * 1024))
    return destination
