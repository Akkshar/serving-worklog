# Armoury Crate settings for the E1+E2 session (2026-12-03)

The user took a screenshot of the Armoury Crate Home page at about 11:10 IST on 2026-12-03, just before the first E1+E2 run, and pasted it into the Claude Code chat. The image file itself was not saved to disk. If it is added later, it goes next to this file as `armoury-crate-2026-12-03.png`. What it shows, transcribed:

| Field | Value on screen |
|---|---|
| Machine | ROG Zephyrus M16, 12th Gen Intel Core i9-12900H, NVIDIA GeForce RTX 3070 Ti Laptop GPU GDDR6 @ 8GB 256 bits |
| **Operating Mode** | **Manual** (selected; the other choices are Windows, Silent, Performance and Turbo, with an "Edit Manual Mode" button) |
| GPU Max TGP | 120 W |
| GPU frequency, usage, temperature | "Power Saving" (dGPU asleep, idle) |
| CPU Fan / GPU Fan at idle | 3800 RPM / 2800 RPM; Fan Acoustics 36.2 dBA |
| CPU at idle | 4438 MHz, 2 % usage, 45 °C |

**Not on this page:**
- **The Manual-mode fan curve and power limits** (behind "Edit Manual Mode"). They were not captured.
- **GPU mode.** The user switched to **Standard** earlier (step 0, 2026-12-02). Windows `nvidia-smi` shows `display_active = Disabled`, which fits Standard (hybrid) mode.

**Cross-check with the registry** (`asus-settings-*.txt`): `ThrottlePlugin\External` has `EnabledModes = 31` (five mode bits) and `SelectedMode = 16` (the fifth bit). That fits Manual being the fifth of the five modes shown. The other raw values (`ThrottleModeOnAC = 4`, `ThrottleModeOnDC = 1`) are kept verbatim and not decoded.

**Power limit:** Windows `nvidia-smi` reports an enforced power limit of 107 W. Armoury Crate shows Max TGP 120 W. Both numbers are recorded as read, with no claim about how they relate.
