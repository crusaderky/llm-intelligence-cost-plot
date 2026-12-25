# AGENTS.md

## Workflow

- **After EVERY change to `scripts/plot.py`, no exceptions:**

  a. Run `pixi r plot`
  b. Inspect the generated plots in `plots/` (use `read` tool on the PNG files)
  c. Double-check they look correct: axes, labels, data series, layout, special glyphs.

  Do not consider the task done until the plots have been visually verified.

- Run `pixi r lint` before finishing if you touched any code or markdown. Note: `mdformat`
  rewrites markdown files in place — check `git diff` afterwards, as it may reflow
  README.md more than expected.

## Structure

One plotting script, `scripts/plot.py`, and one data file, `data.toml`. All model data, the
publisher colors and the hardware prices live in `data.toml`, loaded and validated with
pydantic at import time; label placement is automatic, so adding a model = adding one row
and re-running. The `PLOTS` list in `scripts/plot.py` defines which filtered views get generated.

The `[[models]]` array in `data.toml` holds `kind = "model"` and `kind = "effort"` rows,
converted to `Model | ModelEffort` and then flattened into the `list[Model]` (`MODELS`)
that the plots and the refresh actually read. The AA record name/slug for each row lives
on the row itself (the old `AA_LOOKUPS` table was merged in), with `aa_derived = true`
for rows that must not have their AA values refreshed.

## Label placement

`place_labels` picks every label's slot itself (`CANDIDATES`, in preference order, then
repair rounds and a settle pass). Leave it automatic unless a label genuinely reads as
another model's — then hand-pin that one label in `LABEL_PINS`, keyed by
`(plot stem, drawn label text)`, where the text is the name as that view renders it
_without_ the `⚡`/mask glyph; when one model's datacenter and local rows share that text
in one view, append the icon key (`"bolt"`, `"mask"`, `"beer"`, or `None`) as a third
tuple element to pin one row only. A pin is hard: that slot is the only one tried, the label
claims it before the automatic ones arrange around it, the settle pass leaves it alone,
and a pinned label is exempt from the height-order rule (its leader line is what asserts
the pairing). Re-check `pixi r plot -- -v` after pinning: it reports residual overlaps,
order and leader/dot grazes, and a pin can force one the other labels cannot escape.

The all-models PNG alone caps the search (`PlotSpec.png_label_slots`): a crowded dot
tries only the first N slots and is left unnamed when all of them are taken, which keeps
the screen-sized view legible. An isolated dot searches the whole ladder instead — the
model that owns a corner has no near slot inside the frame at all, so a cap would leave
the plot's headline model nameless. `pixi r plot -- -v` prints a `DROPPED` line for
every label the cap refused: expected for the left-edge pile, a bug anywhere else.

## Adding or refreshing a model

Follow `.agents/skills/refresh-models/SKILL.md`: `pixi r refresh-models` re-fetches the
AA and OpenRouter numbers for every existing model and writes them straight into
`data.toml`. Read the printed change list and `git diff data.toml` before accepting it.
`.agents/skills/aa-lookup` is the low-level AA query tool it builds on.

Each `[[models]]` row holds the fields of one `Model` (or `ModelEffort`) dataclass;
`publisher`, `name`, `intelligence` and `provider_type` are the leading columns. pydantic
validates the file before plotting. The displayed price per task is derived on demand by
`Model.price_per_task()` (see README for the full rationale):

- `ProviderType.DATACENTER` — AA's token mix for the task, priced at OR's synthetic
  effective prices:

  - `aa_cost_per_task` is a three-element TOML array `[input, output, cached_input]`,
    loaded as `PricedTokens(input_, output, cached_input)`
    (`input_` = nonCacheInput + cacheWrite, `output` = reasoning + answer,
    `cached_input` = cacheRead; the three sum to the total). A `cached_input` of
    0.0 means "AA reports no cache reads for this model", which is also how the
    refresh writes the model whose cache price AA leaves unset.
  - `aa_sticker_price` is the same three-element array in USD per **1M tokens**: the
    sticker price each stream was billed at. Cost ÷ price x 1e6 recovers the token counts.
  - `or_eff_input_price` / `or_eff_output_price` (USD per 1M tokens) come from OR's
    trailing-week effective-pricing chart: every endpoint instance is priced at its mean
    effective price over the window's days, then instances are averaged weighted by the
    share of the model's tokens they served (free endpoints dropped). Never use OR's
    spot "cheapest provider" price, and not the old quintile/median reduction either —
    it priced providers nobody routed to. A model OR serves only through free
    endpoints has no paid instance for that reduction, so hand-write both fields as
    `0.0`. Keep AA's published cost split and sticker price in the price arrays even
    though no token mix is billed; use `[nan, nan, nan]` only when AA publishes none.
  - The total (`sum()` of the split) stays as the fallback price when the OR price
    is missing, and as the delta plot's
    baseline; read it with `Model.aa_total_cost_per_task()`.
  - `or_slug` prices nothing itself: it is the OpenRouter offer the effective prices
    were fetched for, and what the refresh keys on.

- `provider_type = "local"` — electricity to generate the task on the RTX 3090 rig
  (`RTX3090_POWER_DRAW`; every local measurement was taken on that card).
  Runtime comes from `Model.local_token_counts()`, which is `aa_token_counts()`
  with the cached input zeroed (free on a local rig), times
  `local_speed = [prefill, decode]` in tokens/second. Both rates are measured on the
  rig; prefill is currently a hand-typed guesstimate at 10x decode — replace it
  with the measured number when there is one. The `⚡` is appended
  automatically.

- `hardware_bom` — the hardware-cost plot's x, independent of the per-task price: the
  one-off bill of the cheapest rig that runs the model. It is a sympy expression over
  the `[hardware_prices]` keys in `data.toml`, evaluated into `Model.hardware_cost` by
  `__post_init__`:
  `"DGX_SPARK*3+QSFP112_CABLE*3"` is three Sparks cabled together, the same rig as
  `3 * (6000 + 112)`. An unknown name raises instead of pricing at zero. `None` leaves
  the model off that plot. `hardware_only = true` keeps a model with no OR prices and
  no AA cost split on that plot alone: `_priced` filters it out of all price views,
  `price_per_task()` returns NaN for it, and the AA index still refreshes. Its rig
  still competes on the hardware plot's Pareto frontier.

A publisher appearing for the first time must be added to `[publishers]` in `data.toml`
with its artificialanalysis.ai color, or loading the file raises.

### Effort ladders

A model sold at several thinking levels (low/medium/high/xhigh/max) is one
`kind = "model"` row — any one rung, tag and all — plus one `kind = "effort"` row per
other rung, listed directly after it. An effort row carries only `name`, `intelligence`,
`aa_cost_per_task`, `estimated_intelligence` / `estimated_cost` and its own AA record
fields. `name` is that rung's own
label, `"GPT-6.2 Sol (max)"`:
`expand_model_efforts` splits it with `_split_effort` and matches the stem against the
rows above, so the base row is found by name, not by position. Each rung becomes
`Model.effort()`, which clones the base row swapping the name tag, the intelligence and
the cost split (and each estimated flag when passed) and inherits the rest — publisher, provider
type, AA sticker price, OR permaslug and its effective prices, hardware, flags — because a
ladder is one offer burning a different token mix per rung. A rung that differs in
anything `effort()` does not swap is no rung: write it as a full `Model` row, as the
`DeepSeek V4.1 Flash 1214` quantisations are, which change `local_speed` and
`hardware_bom` too. Two rows sharing one stem — the `Qwen3.8-Flash` and
`Hy4.1-flash` local/datacenter pairs — leave the base ambiguous, so a
`ModelEffort` naming that stem raises rather than guessing a twin.

A rung inherits `hardware_bom`, so a local ladder would plot the same rig twice.
`local_hardware` sets `one_per_model`, and `_one_per_model` keeps only the highest-effort
rung (rows group by OR permaslug, else by name with the effort tag dropped), which
`label_of=_clean_label` then draws without the tag: one rig, one point, one name. That
dedup is what lets `GLM-5.3-Flash (high)` be a rung at all, next to the `(max)` row that
carries its Strix Halo `hardware_bom`. Only the words in `EFFORT_TAGS` are effort tags,
so the DeepSeek `UD-*` quantisations — different rigs, different points — never collapse.

## Render markers

Only the `⚡` is still a name string (`__post_init__` splices it into local models) —
do not "clean it up". The mask is a boolean field on `Model` and the tankard is derived
from the OR prices, never text in a name:

- `⚡` → lightning bolt icon (local electricity cost)
- `free_on_openrouter` → beer tankard icon (both OR effective prices are `0.0`, so the
  datacenter offer costs $0/task). Excluded from the Pareto frontier on the price
  plots, but not on the hardware plot, where the rig is a real cost; the price-delta
  plot shows it at -100% even with a NaN AA baseline. Hidden on the hardware plot.
- `trains_on_your_data=True` → thief mask icon (provider trains on your data); excluded
  from the Pareto frontier
- `available_datacenter=False` / `available_local=False` → grey strikethrough text in the
  views that flag governs (all price views use `available_datacenter`, the hardware view
  uses `available_local`, via `PlotSpec.available_of`); excluded from the Pareto frontier
  and given a "Not publicly available" legend entry
- `estimated_intelligence=True` / `estimated_cost=True` → hollow dot (that number is not
  published by AA for this exact model: extrapolated, frozen, or hand-entered). `Model.estimated`
  is true when either flag is. `PlotSpec.hollow_of` decides which rows draw hollow per
  view: all price views use `m.estimated`, while `local_hardware` uses only
  `m.estimated_intelligence` because its x axis is a rig, not a token price. The legend
  entry follows the same predicate.

Pareto eligibility is per view: `PlotSpec.frontier_eligible_of` defaults to dropping
free offers and hardware-only rows on price plots, while the hardware plot overrides it
to keep both. Availability is handled separately by `PlotSpec.available_of`.

A view can drop a glyph entirely with `PlotSpec.hidden_icons` (labels and legend entry
alike); the hardware plot hides `bolt` because its filter admits only local models, and
`beer` so a free datacenter row's rig never carries the price marker.

A publisher appearing for the first time must be added to `[publishers]` in `data.toml`
with its artificialanalysis.ai color, or loading the file raises.

## Keep README.md in sync

README.md states specific scores, prices, and model lists in prose. Any data change that
contradicts it (new/removed models, changed intelligence or cost) requires updating the
README text, not just the plot. Every headline hardware price in README's "Larger local
models" table must equal the **Build total** of its table in `Hardware_BOM.md`; follow
`.agents/skills/refresh-hardware-bom/SKILL.md` when re-pricing hardware or syncing those
totals into `[hardware_prices]` in `data.toml`.

## Reproducibility gotchas

SVG output is deliberately deterministic (`svg.hashsalt` set, `<dc:date>` stripped) so
unchanged data produces a byte-identical file and git stays clean. Don't remove these
workarounds; a dirty diff on an unchanged-data rerun means something regressed.

Always write a multiplier as ASCII `x` (U+0078), never the U+00D7 multiplication sign:
GitHub's heading anchors delete U+00D7 as punctuation, so `## 2x DGX Spark` anchors as
`#2x-dgx-spark--…` while the multiplication-sign spelling anchors as `#2-dgx-spark--…` —
swapping one for the other silently breaks every link to that section. The ASCII form also
matches how the link texts are written. Keep the repo free of it so
`grep -rnP '\x{00d7}' $(git ls-files)` stays a clean zero-result invariant.

matplotlib can't render color emoji — the ⚡ and thief-mask glyphs are hand-built vector
paths (`ICON_PATHS`). If a glyph looks wrong in the output, check the path definition,
not the font.
