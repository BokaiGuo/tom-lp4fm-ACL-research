# Deterministic reproduction briefs

## Shared style

- Canvas: full two-column manuscript width, approximately 178 mm.
- Typeface: DejaVu Sans, 7--9 pt at final size.
- Ink: `#25313B`; muted text: `#65727D`; grid: `#D9E0E4`; row band: `#F4F6F7`.
- Stable profile palette: Qwen2.5-7B `#0072B2`; Qwen2.5-3B `#56B4E9`; Llama `#D55E00`; DeepSeek `#8E63B0`; Mistral A `#009E73`; Mistral B `#006D5B`.
- Export: editable PDF/SVG text plus a 400 dpi PNG preview; TrueType PDF text and unconverted SVG text.

## Measurement-gap robustness

- 1 x 2 GridSpec: table-like label axis (1.62) and quantitative axis (1.0).
- Shared y geometry with three softly banded control blocks and small inter-block gaps.
- Horizontal confidence intervals and direct percentage labels.
- Percent x axis, 0--39%; zero reference; no separate legend.

## Complete-sequence topology boundary

- 1 x 3 aligned panels with a shared categorical y axis.
- Existing panel-specific x limits are retained because magnitudes differ substantially.
- Filled marker means interval excludes zero; open marker means interval includes zero.
- One shared status key and one shared interaction-axis label.

## Greedy-generation summary

- 1 x 2 panels with near-equal widths.
- Panel A: two thin 0--100% tracks, point/interval marks, direct values, and short colored gate ticks.
- Panel B: three-row forest plot with direct signed point estimates and the shared filled/open status key.
- No full-height gate rules and no filled horizontal bars.
