# ChurroIR — a surface-graph intermediate representation for layout-aware historical transcription

Version 0.2 (2026-10-14; first drafted as "PGIR", v0.1). Implemented in `churroir.py` (model, parser, printer,
validator; still reads v0.1 `pgir`/`page` syntax), with importers for the ECPO *Jingbao* ground truth
(`import_ecpo.py`) and the Clm 3501 pipeline records (`import_clm.py`), and an agent bridge (`from_agent.py`).
Files use the extension `.cir`.

The name follows the CHURRO line of work (model and dataset, Stanford OVAL); the IR itself is model-agnostic —
the teacher agent emits it as well as any student. It builds on TEI (surfaces, zones, `choice`, `gap`), PAGE-XML
and ALTO (regions, lines, reading order), the ECPO schema (per-element writing mode) and W3C Web Annotation.

## Why

A transcription is not a string. On a glossed legal manuscript the meaning lives in relations — which gloss
comments on which word of the text, which key letter cues which note, which mark abbreviates what and on what
evidence. On a Republican-era Chinese newspaper it lives in layout — vertical right-to-left columns beside
horizontal right-to-left headlines, articles that are not rectangles, items that continue on another page.
CHURRO's own evaluation puts printed Chinese at 6.2 normalised-Levenshtein for the best open model and 14.4 for a
per-page oracle over every system, and attributes it to vertical text, non-rectangular article boundaries and
reading order (arXiv 2509.19768, Tables 1–2).

ChurroIR makes those relations explicit, typed and checkable. In the JIT-compilation framing it is the **IR**: the
teacher agent emits ChurroIR, the student is compiled to emit ChurroIR, and **guards are checks on the IR** — the Gold
Manual's rules and a newspaper's structural rules become validator rules instead of prose.

## Model

```
document ─┬─ surface ── zone ─── block ─── line ── text (diplomatic, with inline spans)
          └─ unit  (a logical item: article, advertisement, gloss, note …) groups zones/blocks
relations: typed edges between any addressable nodes or text spans
annotations: typed facts about a text span
```

* **surface** — one written surface, `kind` ∈ `page` `fold-middle` (a newspaper fold's central strip, 中縫) `scroll`
  `roll` `leaf` `opening` `inscription` `other` (TEI's term: a page is one kind of surface). `mode` (`horizontal-tb` | `vertical-rl` | `vertical-lr`) and `dir` (`ltr` | `rtl`) are
  the page default; `script` (`latn` | `hant` | …).
* **zone** — a physical region with one writing mode: a column, a gloss block, a margin strip, an advertisement
  box. Optional geometry `box=x,y,w,h` or `poly=x,y;x,y;…` in page pixels. `kind` comes from the profile.
* **block** — a paragraph-level part of a zone with a role (`title`, `byline`, `body`, `lemma`, `gloss`, …).
  A zone with a single block may omit it (an implicit block `B1`).
* **line** — one line of ink, in reading order within its block. Text is diplomatic: abbreviations as written.
* **unit** — a logical item that may span zones or pages (an article continued on page 4; a gloss in two columns).
* **hand** — declared once (`hand H2 desc="later cursive" layer=2`), referenced by `hand=` on any zone, block, line or
  annotation; an `addition` annotation records text added by a hand in a later layer; `precedes` orders layers.
* **table** — a zone of kind `table` whose blocks are `row` / `header` and whose lines are cells (`col=`, `span=`).
* **witness** — another copy or edition, declared once (`witness W2 ref="…"`); its nodes are addressed `W2:S1.Z3.L4`
  for `parallel` and `variant` relations (collation across copies).

### Addresses

`S1` surface · `S1.Z3` zone · `S1.Z3.B2` block · `S1.Z3.B2.L4` line (block may be omitted: `S1.Z3.L4` = block 1) ·
`A329` unit · `W2:S1.Z3.L4` a node in another witness. A **span** is a line address plus a quoted substring, `S1.Z3.L4 "imperatoris"`, with `#n` for the
n-th occurrence: `S1.Z3.L4 "et"#2`. Quoting instead of offsets is deliberate: models copy strings reliably and
count characters badly.

## Text syntax

One statement per line; `#` starts a comment; indentation is cosmetic. Strings are JSON strings.

```
churroir 0.2
doc jb_3795_1939-04-21 profile=newspaper title="晶報" source="ECPO GT (CC-BY 4.0)"

surface S1 kind=page side=recto n=6 mode=vertical-rl dir=rtl script=hant
zone Z1 kind=margin mode=horizontal-tb dir=rtl
  line L1 "中華民國二十八年四月廿一日　晶報　星期五　第六版"
zone Z2 kind=article ref=ecpo:329
  block B1 role=title
    line L1 "胡毓坤與富雙英"
  block B2 role=byline
    line L1 "（知止）"
  block B3 role=body
    line L1 "僞開封綏靖委員會主持人之胡毓坤及富雙英，飲彈畢命，今已徵實，聞爲"
unit A329 kind=article zones=S1.Z2 ref=ecpo:329

order S1: Z1 Z2 Z3 Z4                       # reading order of zones on a page
rel continues S1.Z9 -> S2.Z4                 # item flows on
ann glyph S1.Z2.B3.L2 "隸" ids="⿺𠃊𥃭" note="font-dependent variant"
```

The same statements on the manuscript (profile `manuscript`):

```
doc clm3501_p_00060 profile=manuscript shelfmark="Munich, BSB, Clm 3501" folio=29v
surface S1 kind=page mode=horizontal-tb dir=ltr script=latn
zone Z1 kind=text-column hand=H1
  line L7 "ꝑ imperatoris ꝯstitutionem"
zone Z2 kind=gloss-column hand=H1B
  block B4 role=gloss
    line L1 "imperatoris .i. principis"
zone Z3 kind=key-letter
  line L4 "f"
unit G12 kind=gloss zones=S1.Z2.B4
rel glosses S1.Z2.B4 -> S1.Z1.L7 "imperatoris" lemma="imperator"
rel cues S1.Z3.L4 -> S1.Z2.B9
ann abbr S1.Z1.L7 "ꝑ" expan="per" evidence=G
ann abbr S1.Z2.B4.L1 "aḡtis" expan="agnatis" evidence=external authority="bank:notae_iuris" rival="argumentis"
ann gap S1.Z2.B4.L3 "[...7...]" glyphs=7 unit=minims
ann unclear S1.Z1.L9 "cōdınoıııs" candidates="conditionis|condicionis"
```

## Vocabulary

| | common | manuscript profile | newspaper profile |
|---|---|---|---|
| zone `kind` | `other` | `text-column` `gloss-column` `marginal-note` `key-letter` `display` `running-head` `foliation` `interlinear` `residual` | `article` `advert` `image` `margin` `head` (masthead) `other` |
| block `role` | `body` | `gloss` `lemma` `note` `signature` `rubric` | `title` `subtitle` `byline` `body` `caption` `price` |
| unit `kind` | | `gloss` `note` `law` (a lex/§ of the text) | `article` `advert` `image` `notice` |
| relation | `order` `continues` `part_of` `caption_of` | `glosses` `cues` `inserted_at` `corrects` `cites` `straddles` | `title_of` `byline_of` `jump` (article continued elsewhere) |
| annotation | `gap` `unclear` `glyph` `lang` | `abbr` `correction` `rubricated` `reading` (an adjudicated span with its evidence class) | `emph` (circled/black-square marks) |

**The vocabulary is open.** A profile gives defaults; a document may add a type with a definition —
`declare rel citation_anchors_to_line "a marginal citation tied to the text line it cites"` — and the validator then
accepts it. This follows the Gold Manual's own position on the founder's markup taxonomy ("ONE INSTANCE of a
standard, not a taxonomy … an exhaustive enumeration of edge types is not achievable in principle").

`evidence` ∈ `G` (the ink admits exactly this) · `external` (a bank selected among letters the ink admits;
requires `authority` and `rival`) · `unresolved` (with a glyph count) — the Gold Manual's classes, unchanged.

## Validation rules (the JIT guards)

A reading that violates a rule is not accepted: in the JIT loop the unit deoptimises to the teacher.

| id | rule | profile |
|---|---|---|
| V1 | ids unique; every address resolves; every quoted span occurs in its line | all |
| V2 | writing mode/direction valid; a zone may override its page | all |
| V3 | `order` on a page lists every text-bearing zone exactly once (declared reading order is total) | all |
| V4 | `continues`/`jump` chains are acyclic and join zones of the same unit | all |
| V5 | every text-bearing zone belongs to a unit or is declared `orphan reason="…"` | all |
| V6 | a gap carries its count; a bracketed gap mark `[...]` / `[…]` without a count is an error (printed dot leaders are text) | all |
| V7 | `abbr` has `expan` and `evidence`; a `reading` has evidence `G` or `external`; `external` names `authority` and `rival` | manuscript |
| V8 | layer gate: the abbreviation's base letters occur, in order, in its expansion | manuscript |
| V9 | every `gloss` unit is tied by `glosses` to a span of a text zone, or declared `untied reason="…"` | manuscript |
| V10 | every `cues` source is a key-letter zone line; a cue letter is not repeated in its series | manuscript |
| V11 | an `article` unit has a `body` block; at most one `title` | newspaper |
| V12 | every `hand=` names a declared hand; an `addition` says whose hand added it | all |
| V13 | an address into another copy uses a declared witness | all |
| V14 | a table's blocks are rows/headers and its rows have the same width (spans counted) | all |

## Mappings

* **ECPO XML ⇄ ChurroIR** (`import_ecpo.py`): `fold` → document, `div[type=page]` → page (`page`/`n`/`mode`/`dir`),
  child `div[type]` → zone (`itemid` → `ref` and unit), `p` → block, `lb` → line ends, comments on glyph variants
  → `ann glyph`, `pb` inside an item → a continuation onto the next page.
* **Pipeline records → ChurroIR** (`import_clm.py`): `records/layout` zones, `records/gloss` units, H/agent decisions as
  `ann abbr|gap|unclear` with evidence, founder's markup edges as `glosses`/`cues`.
* **ChurroIR → TEI** (planned): `sourceDoc/surface/zone` for geometry, `div/ab/lb` for text, `choice(abbr,expan)` with
  `@cert`/`@resp` for evidence, `gap/@quantity`, `note[@target]` for `glosses`.

## Latin manuscript extension (v0.3)

**Text layers.** `text S1.Z1.L7 layer=expansion "…"` (also `normalized`, `translation lang=en`) attaches an aligned
layer to a line. The pipeline's cross-layer gate is rule **V8**: every base letter of the lower layer (diplomatic →
expansion → normalized) is matched, in order, by a letter of the upper layer or absorbed by a gap `[...n...]`
declared in it; the upper layer may add letters (it supplies what was omitted) but may not substitute them. Base
letters follow the repo's `seat_score.skel`: marks and signs dropped, u/v and i/j folded.

**Abbreviations.** `ann abbr SPAN expan="…" type=suspension|contraction|superscript|sign|tironian|nota-iuris|other
mark="…" bank=notae:<ids> evidence=G|external [authority= rival=]`. `bank` links the Cappelli entries of the
project's notae iuris inventory (`records/authority/notae_iuris.json`, 14,329 entries).

**Citations (allegationes).** `ann cite SPAN resolved=yes|ambiguous|no work=… ref="D 3.1.3" rubric=… incipit=…
[reason=…]`, produced by the repo's `tools/allegatio_parse.py` from closed authority files only. Rule **V15**: a
resolved citation carries `ref`; an unresolved or ambiguous one carries `reason`.

**Apparatus marks.** `lemma` (a gloss's incipit), `paragraph-mark`, `manicule`, `initial`, `rubric`, `signe` (a
sign of reference, tied by `rel cues` to what it cues), `correction kind=deletion|insertion|substitution|expunction|
erasure|transposition hand=…`, `addition hand=…`.

`dsl/latin_enrich.py` builds these from an agent episode without inventing text: abbreviations by aligning the
agent's own diplomatic and expansion words (first letter kept, letters only omitted), citations by the repo's parser.
