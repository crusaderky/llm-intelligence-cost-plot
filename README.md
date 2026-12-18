# LLMs: Intelligence vs. cost

**Last updated:** 2026-12-18

[ArtificialAnalysis](https://artificialanalysis.ai) is a website that benchmarks the
intelligence of various LLM models. They publish a headline _Intelligence Index_, which
is calculated as the mean output of the curated selection of benchmarks they run on each
model. It's a decent finger-in-the-air measure of how smart a model is overall.

AA also records useful information — namely, how much it cost them to run the
benchmarks. Since the benchmarks are the same across all models, this offers a good
indicator of how much it will cost a user to run each model, in relative terms.

One of their main plots is the [Intelligence vs. cost
plot](https://artificialanalysis.ai/#intelligence-comparison-tabs), which shows the
Pareto frontier, i.e. the cheapest model that can achieve each intelligence score. This
frontier is important, because using a super-intelligent and super-expensive model to
accomplish menial tasks that could be done by a much dumber and cheaper one is just a
waste of money.

Over time, I've become progressively more irritated by this plot, for a few reasons.

## Why AA's plot is misleading

The first issue I have with it is that it uses a logarithmic scale on the cost axis.
Using a log scale is the only way to make you spot the difference between a model that
costs $0.03 per task and one that costs $0.10, while the same plot contains a model
that costs $27 — 900 times as expensive. However, the net result is that the
viewers can no longer appreciate the immensity of the price difference between the cheap
models and the heavy ones; nor can they realize how inconsequential the price
differences are between the cheap models.

The second thing that irks me is that it calculates the cost of each task using the
official pricing from the model developers' own API offering. Posted prices are
routinely undercut by what customers actually pay: input cache hit rates fluctuate
substantially over time, some providers sell the exact same weights much cheaper, and
open-weights models in particular can be rented for a fraction of the list price.
[OpenRouter](https://openrouter.ai) publishes, for every provider that serves a model,
what its customers _actually_ pay per input and per output token; this is is what my
plots are built on.

The third and final issue is that local models — those that can fit on consumer hardware
— appear on the plot at their datacenter pricing, which is always very expensive in
proportion to the intelligence you buy with it and ultimately not something any real
user will actively want to buy.

## I made my own plots

All intelligence index scores are from ArtificialAnalysis. All points are
benchmarked at maximum thinking effort where not explicitly stated otherwise.

The X axis shows the cost of one Artificial Analysis Intelligence Index task, derived
from AA's benchmark task size and the prices OpenRouter's users actually pay for the
same tokens, rather than from the developers' sticker prices. Later in the document
I explain how I calculated these numbers.

In the first plot we see the current offering with the most intelligent (and expensive)
models.

A good rule of thumb for reading the intelligence axis: a one-point difference is
unlikely to be noticeable by most, while a 5-point gap is substantial. It's important to
point out that an intelligence score of 31, which is the rock bottom in this first plot,
is roughly what the smartest models in the world in April 2026, GPT-5.5 and Opus 4.7,
could deliver. That comparison is approximate: AA republished its index in December
2026, and every score it still publishes moved down by 4-18% at the same time as its
cost per task moved up by 10-48%.

Models in grey with a strikethrough are not offered to the public yet: no datacenter
endpoint on the price plots, no downloadable weights on the hardware plot.

Models whose positions rely on data ArtificialAnalysis has not published are drawn as
hollow circles; their scores or token mixes are extrapolated or estimated (the details
are in the list of differences below). The December 2026 index refresh also stopped
scoring twelve records this page plots — MiniCPM5-15B-A2.5B, LFM3-1.7B, Qwen3.8-27B,
both Qwen3.8-Flash rows, the Qwen4-35B-A3B (high) rung, GLM-5.3, Gemini 3.8 Flash,
Step 5 Preview, MiMo-V2.6-Flash, MiniMax-M3.1-Flash and Ling 3.2 Flash — while still
listing the models themselves. Those twelve keep their last published values, but left
as they were they would have sat on the superseded scale, ~8% too intelligent and ~17%
too cheap next to everything AA did rescore. So each was carried over by the median
shift of the 66 records AA did republish: intelligence x 0.919885107294, and the cost
split (hence the token mix and the price per task) x 1.203095945644. Both factors are
recorded in data.toml next to the numbers they produced, and the OpenRouter prices were
refreshed as usual, so what is estimated here is the task's size, not its rate.

<a href="https://raw.githubusercontent.com/crusaderky/llm-intelligence-cost-plot/main/plots/high_intelligence.svg"><img src="plots/high_intelligence.png" alt="Intelligence vs. Price per Task (High Intelligence)"></a>

The green area at the bottom left is where models become _extremely_ cheap. Let's zoom
into it and extend the intelligence plot a bit lower, down to what can run today on a
smartphone.

Some models are marked with a yellow lightning-bolt symbol (⚡). It means that the cost
was calculated as the electricity to run the model locally (details on the calculation
below), since the model is so small that it makes no sense to serve it from a
datacenter. When comparing local models against each other, it also offers a scale of
how long each model takes to complete tasks.

<a href="https://raw.githubusercontent.com/crusaderky/llm-intelligence-cost-plot/main/plots/low_cost.svg"><img src="plots/low_cost.png" alt="Intelligence vs. Price per Task (Low Cost)"></a>

Let's merge the two plots together to better visualize the diminishing returns in
performance/cost. Again, the area that's common to all plots is highlighted in green.
**CLICK TO ENLARGE** to admire it in all its zoomed-in glory.

<a href="https://raw.githubusercontent.com/crusaderky/llm-intelligence-cost-plot/main/plots/all_models.svg"><img src="plots/all_models.png" alt="Intelligence vs. Price per Task (All Models)"></a>

This is how much each datacenter model's real price per task deviates from the price
ArtificialAnalysis published for it. To the left of zero the OpenRouter reality is
cheaper than AA's sticker price, to the right it is more expensive. Local models are
absent as they have no sticker price to compare with.

<a href="https://raw.githubusercontent.com/crusaderky/llm-intelligence-cost-plot/main/plots/price_delta.svg"><img src="plots/price_delta.png" alt="Intelligence vs. Δ from AA's Price per Task"></a>

## Running locally

Up to a certain point, one can argue that the cost of hardware is zero. Qwen3.8-Flash,
Hy4-flash and Mistral 5 Nano need, as a minimum, 16 GB VRAM and 64 GB host RAM to run
locally, which doubles as a very desirable general purpose/gaming PC costing ~$1,900
with used GPU and memory; less when the whole machine is bought used.

However, not including the cost of hardware stops being defensible once you upgrade
beyond 64 GB RAM, as almost nobody needs that much RAM if not for AI. Once you factor in
the initial expense for hardware, datacenter offering becomes much cheaper overall no
matter how aggressively you squeeze tokens out of your rig.

In the following table we have all recent models that _can_ be run locally, although
their up-front hardware cost grows very rapidly. See component-level breakdown in
[Hardware_BOM](Hardware_BOM.md).

| RAM | Hardware | Price | Models |
| --- | --- | --- | --- |
| 4 GB unified | [Entry-level mobile phone](Hardware_BOM.md#mobile-phone--4-gb-unified) | $140 | LFM3-1.7B |
| 12 GB unified | [Google Pixel 9](Hardware_BOM.md#mobile-phone--12-gb-unified) | $400 | Majorana-1<br>MiniCPM5-15B-A2.5B |
| 16 GB unified | [Ryzen AI 300/400 laptop (Strix/Gorgon Point)](Hardware_BOM.md#ryzen-ai-300400-laptop-strixgorgon-point--16-gb-unified) | $700 | Inkling 2 Mini (SQ-10 on [Strata](https://github.com/Niko1221/Strata)) |
| 32 GB unified | [Ryzen AI 300/400 laptop (Strix/Gorgon Point)](Hardware_BOM.md#ryzen-ai-300400-laptop-strixgorgon-point--32-gb-unified) | $1,170 | Qwen4-35B-A3B (IQ4_XS on [Strata](https://github.com/Niko1221/Strata))<br>Inkling 2 Mini (IQ3-S on [Strata](https://github.com/Niko1221/Strata)) |
| 24 GB VRAM + 32 GB host | [PC with RTX 3090](Hardware_BOM.md#pc-with-rtx-3090--24-gb-vram--32-gb-host) | $2,528 (used) | Qwen-3.8-27B (IQ4) |
| 16 GB VRAM + 64 GB host | [PC with RTX 5060 Ti](Hardware_BOM.md#pc-with-rtx-5060-ti--16-gb-vram--64-gb-host) | $1,940 (used) | Qwen3.8-Flash (Q3 on [Strata](https://github.com/Niko1221/Strata))<br>Hy4-flash (2.76 bpw on [Project Maya](https://github.com/mw00/project-maya))<br>Mistral 5 Nano |
| 24 GB VRAM + 128 GB host | [PC with RTX 3090](Hardware_BOM.md#pc-with-rtx-3090--24-gb-vram--128-gb-host) | $3,129 (used) | DeepSeek V4.1 Flash (IQ1 on [Project Maya](https://github.com/mw00/project-maya) / [Xolotl](https://github.com/Indras-Mirror/Xolotl))<br>Any model from the 128 GB unified row below |
| 48 GB VRAM + 256 GB host | [Epyc DDR4 PC with 2x RTX 3090](Hardware_BOM.md#epyc-ddr4-pc--48-gb-vram--256-gb-host) | $7,318 (used) | Step 5 (Q3)<br>DeepSeek V4.1 Flash (Q2 on [Project Maya](https://github.com/mw00/project-maya) / [Xolotl](https://github.com/Indras-Mirror/Xolotl))<br>Ling 3.2 Flash (IQ3)<br>MiniMax M3.1 Flash (Q3)|
| 96 GB unified | [Mac Studio M5 Ultra 96 GB](Hardware_BOM.md#mac-studio-m5-ultra--96-gb-unified) | $5,499 | Qwen3.8-Flash (Q4 on [DwarfStar](https://dwarfstar.sh/)) |
| 128 GB unified | [Strix Halo](Hardware_BOM.md#strix-halo--128-gb-unified)<br>[Mac Studio M5 Max 128 GB](Hardware_BOM.md#mac-studio-m5-max--128-gb-unified)<br>[DGX/RTX Spark mini PC](Hardware_BOM.md#dgx-spark--128-gb-unified)<br>[MacBook Pro M5 Max 128 GB](Hardware_BOM.md#macbook-pro-m5-max--128-gb-unified) | $3,099<br>$5,399<br>$5,999<br>$6,999 | GLM-5.3-Flash (IQ3)<br>MiMo-v2.6-Flash (3.0bpw)<br>Qwen3.8-Flash (Q4 on llama.cpp / [Halogen](https://github.com/peonist-ai/halogen-flash-server) / [Gufo](https://github.com/gufo-org/gufo/) / [DwarfStar](https://dwarfstar.sh/)) |
| 192 GB unified | [Gorgon Halo](Hardware_BOM.md#gorgon-halo--192-gb-unified) | $6,199 | DeepSeek V4.1 Flash (IQ2)<br>Ernie-5.5-flash-preview (IQ3)<br>MiniMax M3.1 Flash (IQ3)<br>Mistral 5 Flash |
| 256 GB unified | [2x Strix Halo](Hardware_BOM.md#2x-strix-halo--256-gb-unified) | $6,213 | DeepSeek V4.1 Flash (Q2 on [StrixFold](https://github.com/Shoestring-dev/StrixFold)) / [Gufo](https://github.com/gufo-org/gufo/) |
| 256 GB unified | [Mac Studio M5 Ultra 256 GB](Hardware_BOM.md#mac-studio-m5-ultra--256-gb-unified)<br>[2x DGX Spark](Hardware_BOM.md#2x-dgx-spark--256-gb-unified) | $10,799<br>$12,214 | Same as the 256 GB Epyc build above |
| 384 GB unified | [3x DGX Spark](Hardware_BOM.md#3x-dgx-spark--384-gb-unified) | $18,321 | Hy4 (IQ3)<br>GLM-5.3/5.4 (IQ4)<br>DeepSeek V4.1 Flash (MXFP4)<br>Ling 3.2 Flash (NVFP4)<br>MiMo-v2.6-Pro (3.0 bpw) |
| 512 GB unified | [4x DGX Spark](Hardware_BOM.md#4x-dgx-spark--512-gb-unified) | $24,428 | Amazon Ergo (3.3bpw)<br>Step 5 (NVFP4)<br>Hy4 (Q4)<br>GLM-5.3/5.4 (NVFP4) |
| 1 TB unified | [8x DGX Spark + QSFP-DD switch](Hardware_BOM.md#8x-dgx-spark--qsfp-dd-switch--1-tb-unified) | $49,647 | MiniMax-M4 (3.0 bpw)<br>Kimi K3.1 Pro (3.0 bpw) |

In this plot, the X axis is the upfront expense. Running electricity prices are
negligible in comparison.

<a href="https://raw.githubusercontent.com/crusaderky/llm-intelligence-cost-plot/main/plots/local_hardware.svg"><img src="plots/local_hardware.png" alt="Intelligence vs. Hardware Price (Larger Local Models)"></a>

## Conclusion

There is an immense difference in cost between the state-of-the-art models from
Anthropic and OpenAI and the much cheaper Chinese models: the former are [too expensive
even for large
corporations](https://www.tomshardware.com/tech-industry/artificial-intelligence/ai-cost-crisis-hits-tech-giants-as-employee-tokenmaxxing-backfires-agentic-ai-eats-up-to-1000x-more-tokens-than-standard-ai-sparks-corporate-pullback-at-microsoft-meta-and-amazon),
while the latter can be as cheap as a mobile phone subscription.

How much extra intelligence emptying the wallet purchases obeys the law of diminishing
returns: while a top-tier engineer or scientist is probably going to be able to
appreciate how much better Claude Fable 5.2 at max effort (intelligence score 62,
$60.04/task) is compared to GPT-6.2 Sol at xhigh effort (intelligence 52, $0.97/task —
62x cheaper), most people will have a hard time doing so. Going further down, Hy4-flash
(intelligence 22, $0.070/task — _over 860 times cheaper than Fable_) is visibly less
capable when you give it very sophisticated tasks, like one-shotting a whole coding
project on its own, but it remains _enough_ for 90% of what people actually need. Even
the highly specialized engineers and scientists mentioned above don't actually need the
extra intelligence for a lot of what they do. Finally, an enthusiast gamer can run
Mistral 5 Nano (intelligence 33) or Qwen3.8-Flash (intelligence 26) or Hy4-flash on a
computer they already own, for the cost of electricity (~$0.07/task). MiniCPM5-15B-A2.5B
(intelligence 10) needs only a $400 Pixel 9 for local weights and costs about
$0.015/task in electricity on the measurement rig.

## APPENDIX 1: All the differences between AA's plots and mine

- Changed x scale from logarithmic to linear, because people's money is not logarithmic
- Replaced AA's cost-per-task (measured by AA using the developers' first-party infra
  early in the model's lifetime) with the real up-to-date cost of the same task as
  measured on OpenRouter, described below.
- Changed sub-200-billion-parameter models from datacenter pricing to cost to run locally
  (read below).
- Extrapolated GLM-5.3-Flash at high reasoning effort, by crossing AA scores at max
  effort with [Z.ai's coding scores](https://z.ai/blog/glm-5.3-flash) at different
  effort levels.
- Extrapolated heavily quantized DeepSeek that fits on a 128GB PC from [Unsloth
  benchmarks](https://unsloth.ai/docs/models/deepseek-v4.1-flash).
- Extrapolated intelligence for Gemini 3.5 Flash using benchmarks of Gemini 3.5
  Flash-Lite and Gemini 3.8 Flash; arbitrarily assumed same tok/task as Gemini 3.8
  Flash.
- Majorana-1 (an extreme Inkling 2 Mini quant) is not scored by AA. Using intelligence
  score and tokens per task from Inkling, since _allegedly_ quantization doesn't hurt
  performance.
- MiniCPM5-15B-A2.5B was scored by AA, and AA never published a cost split for these
  free open weights; its 640k input tokens/task are the median of the AA-published mixes
  of the three comparators on its model card. AA stopped scoring it outright in the
  December 2026 refresh, so score and mix are its last published numbers, carried onto
  the current index by the median shift of the records AA did republish (see above).
- Ling 3.2 Flash was scored by AA (likewise frozen and carried over by the median
  shift), but AA never published a cost split; its input and cache token mix is carried
  over from Ling 3.1 Flash 1019.

## APPENDIX 2: Cost calculation for datacenter models

The **price per task** is AA's own benchmark task, priced at what OpenRouter's
customers actually pay for the same tokens. Two steps: work out what the task
spends in tokens, then price those tokens.

**Step 1 — the task's token mix.** AA publishes the cost of one Intelligence Index task
split by token type — uncached input (including cache writes), cache reads, and output
(reasoning plus the final answer) — and the sticker price per token that each stream
was billed at. Dividing one by the other recovers how many tokens of each kind the
task burns:

```text
input tokens  = AA $/task[input] + AA $/task[cached input], each divided by its own sticker price
output tokens = AA $/task[output] / AA sticker output price
```

An agentic task caches aggressively, so most input tokens are cache hits. Opus 5.5 at
max effort, for example, spends 30.0M cached input tokens against 541k uncached ones.

**Step 2 — OpenRouter's real prices.** The spot price of the cheapest provider is far
too volatile to plot (it moves wildly within hours), and the cheapest provider is
sometimes one nobody actually routes to, e.g. because it's too slow or too degraded. So
I use the trailing week and weight by real traffic: for each endpoint instance serving
the model, OpenRouter's _effective_ price — what that instance's traffic actually pays
per input and per output token, after its cache discounts — is averaged over the days of
the week, and those per-instance averages are then averaged again weighted by the share
of the model's tokens that instance served. Finally:

```text
price per task = (input tokens x OR effective input price + output tokens x OR effective output price) / 1e6
```

Note that OR's effective input price is itself already net of that provider's cache hit
rate, so it is applied to the whole input side rather than to cache hits alone. The
result is a real, absolute price for the same task AA benchmarks: **what you pay on
OpenRouter for the tokens that AA's task actually consumes.**.

A model OR carries no price history for keeps AA's own cost per task.

## APPENDIX 3: Cost calculation for local models

Price per task for models marked with the lightning-bolt symbol (⚡) was crudely
calculated as follows:

- Take the tokens AA's benchmark task uses: always the output tokens per task [from
  artificialanalysis.ai](https://artificialanalysis.ai/#intelligence-comparison-tabs),
  plus the uncached input tokens from the same breakdown the datacenter models use.
  Cache hits are free on your own machine, so they are excluded.
- Crudely observe prefill and decode speed (tok/s) on local hardware. All measurements
  were taken on the same RTX 3090 video card from 2020, which today is relatively
  affordable at ~$1,600 (used).
- Measure peak power draw on said hardware when running inference
- Price electricity at $0.2049/kWh, which is the US residential electricity price,
  weighted average by population, as of May 2026.
- Hardware is priced at zero, on the basis that PCs with RTX 5060 Ti to RTX 3090 are
  desirable gaming machines anyways.

Note that there isn't a material difference in electricity costs between different
hardware platforms: a Strix Halo draws less power than an RTX 3090, but it's slower so
it needs to run longer to complete the same tasks.
