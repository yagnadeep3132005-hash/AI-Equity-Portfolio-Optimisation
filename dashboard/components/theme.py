
"""Modern fintech design tokens shared across dashboard charts."""

# Main surfaces
CANVAS = "#080D18"
SIDEBAR = "#0B1220"
CARD = "#111B2D"
CARD_HOVER = "#17243A"
CARD_ALT = "#162238"

# Typography
INK = "#F1F5FC"
MUTED = "#91A0B8"
SUBTLE = "#64748B"

# Accent palette
BLUE = "#4F8CFF"
CYAN = "#27C5E8"
PURPLE = "#9B8AFB"
GOLD = "#F5B942"

# Financial indicators
POSITIVE = "#20C997"
NEGATIVE = "#FF647C"
WARNING = "#F5B942"

# Borders
HAIRLINE = "rgba(148, 163, 184, 0.13)"
BORDER = "#26354D"

# Chart palette
SERIES = [
    BLUE,
    CYAN,
    POSITIVE,
    PURPLE,
    GOLD,
    NEGATIVE,
    "#6D9EFF",
    "#A0AEC0",
]

# Font system
FONT = "Inter, Segoe UI, sans-serif"
MONO = "JetBrains Mono, Consolas, monospace"

# Compatibility with existing charts.py imports.
# This prevents breaking charts that still reference GOLD and SERIF.
SERIF = FONT
